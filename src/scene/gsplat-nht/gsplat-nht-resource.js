import { DebugHelper } from '../../core/debug.js';
import { BoundingBox } from '../../core/shape/bounding-box.js';
import { Vec3 } from '../../core/math/vec3.js';
import { StorageBuffer } from '../../platform/graphics/storage-buffer.js';
import { Texture } from '../../platform/graphics/texture.js';
import {
    ADDRESS_CLAMP_TO_EDGE, BUFFERUSAGE_COPY_DST, FILTER_NEAREST, PIXELFORMAT_RGBA32F, PIXELFORMAT_RGBA32U
} from '../../platform/graphics/constants.js';

/**
 * @import { GraphicsDevice } from '../../platform/graphics/graphics-device.js'
 * @import { GSplatNhtData } from './gsplat-nht-data.js'
 */

// The width of the data textures of the WebGL 2 renderer.
const DATA_WIDTH = 2048;

/**
 * A native Neural Harmonic Textures (NHT) splat resource. It holds the native payload, the
 * anisotropic Gaussians with their harmonic phases and the shared decoder, on the GPU in the layout
 * the renderer of the device consumes: storage buffers on WebGPU, data textures on WebGL 2.
 *
 * @category Graphics
 */
class GSplatNhtResource {
    /**
     * Identifies the resource as a native NHT resource.
     *
     * @type {boolean}
     */
    isNht = true;

    /** @type {GraphicsDevice} */
    device;

    /**
     * @type {GSplatNhtData}
     * @ignore
     */
    data;

    /**
     * The local space bounds of the splat centers.
     *
     * @type {BoundingBox}
     */
    aabb = new BoundingBox();

    /** @type {StorageBuffer|null} */
    _geometryBuffer = null;

    /** @type {StorageBuffer|null} */
    _phaseBuffer = null;

    /** @type {StorageBuffer|null} */
    _weightsBuffer = null;

    /** @type {Texture|null} */
    _geometryTexture = null;

    /** @type {Texture|null} */
    _phaseTexture = null;

    /** @type {Texture|null} */
    _weightsTexture = null;

    /**
     * @param {GraphicsDevice} device - The graphics device.
     * @param {GSplatNhtData} data - The parsed native NHT payload.
     */
    constructor(device, data) {
        this.device = device;
        this.data = data;

        const g = data.geometry;
        const min = new Vec3(Infinity, Infinity, Infinity);
        const max = new Vec3(-Infinity, -Infinity, -Infinity);
        for (let i = 0; i < g.length; i += 16) {
            const x = g[i], y = g[i + 1], z = g[i + 2];
            if (x < min.x) min.x = x;
            if (y < min.y) min.y = y;
            if (z < min.z) min.z = z;
            if (x > max.x) max.x = x;
            if (y > max.y) max.y = y;
            if (z > max.z) max.z = z;
        }
        this.aabb.setMinMax(min, max);
    }

    /**
     * The number of splats.
     *
     * @type {number}
     */
    get count() {
        return this.data.count;
    }

    /**
     * Native raster settings.
     *
     * @type {{near: number, far: number, tile: number}}
     * @ignore
     */
    get raster() {
        return this.data.raster;
    }

    /**
     * The metadata header of the container (source commits, camera presets).
     *
     * @type {object}
     */
    get header() {
        return this.data.header;
    }

    /**
     * @param {ArrayBufferView} data - The data.
     * @param {string} name - Debug name.
     * @returns {StorageBuffer} The buffer.
     * @private
     */
    _storage(data, name) {
        const buffer = new StorageBuffer(this.device, data.byteLength, BUFFERUSAGE_COPY_DST);
        buffer.write(0, data);
        DebugHelper.setName(buffer, name);
        return buffer;
    }

    /**
     * @type {StorageBuffer}
     * @ignore
     */
    get geometryBuffer() {
        this._geometryBuffer ??= this._storage(this.data.geometry, 'NhtGeometry');
        return this._geometryBuffer;
    }

    /**
     * @type {StorageBuffer}
     * @ignore
     */
    get phaseBuffer() {
        this._phaseBuffer ??= this._storage(this.data.phase, 'NhtPhase');
        return this._phaseBuffer;
    }

    /**
     * @type {StorageBuffer}
     * @ignore
     */
    get weightsBuffer() {
        this._weightsBuffer ??= this._storage(this.data.weights, 'NhtWeights');
        return this._weightsBuffer;
    }

    /**
     * @param {Float32Array|Uint32Array} source - Four components per texel.
     * @param {number} format - The pixel format.
     * @param {string} name - Debug name.
     * @returns {Texture} A data texture DATA_WIDTH texels wide.
     * @private
     */
    _dataTexture(source, format, name) {
        const texels = source.length / 4;
        const height = Math.ceil(texels / DATA_WIDTH);
        const padded = new source.constructor(DATA_WIDTH * height * 4);
        padded.set(source);
        return new Texture(this.device, {
            name,
            width: DATA_WIDTH,
            height,
            format,
            mipmaps: false,
            minFilter: FILTER_NEAREST,
            magFilter: FILTER_NEAREST,
            addressU: ADDRESS_CLAMP_TO_EDGE,
            addressV: ADDRESS_CLAMP_TO_EDGE,
            levels: [padded]
        });
    }

    /**
     * @type {Texture}
     * @ignore
     */
    get geometryTexture() {
        this._geometryTexture ??= this._dataTexture(this.data.geometry, PIXELFORMAT_RGBA32F, 'NhtGeometryTexture');
        return this._geometryTexture;
    }

    /**
     * @type {Texture}
     * @ignore
     */
    get phaseTexture() {
        this._phaseTexture ??= this._dataTexture(this.data.phase, PIXELFORMAT_RGBA32U, 'NhtPhaseTexture');
        return this._phaseTexture;
    }

    /**
     * The decoder weights laid out for the fragment decoder: per layer, a row per group of eight
     * output neurons, a texel per input holding the FP16 weights of four neuron pairs.
     *
     * @type {Texture}
     * @ignore
     */
    get weightsTexture() {
        if (!this._weightsTexture) {
            const source = new Uint16Array(this.data.weights.buffer, this.data.weights.byteOffset, this.data.weights.length * 2);
            const output = new Uint32Array(128 * 50 * 4);
            const layers = [[48, 128, 0, 0], [128, 128, 6144, 16], [128, 128, 22528, 32], [128, 16, 38912, 48]];
            for (const [inputs, outputs, offset, row] of layers) {
                for (let group = 0; group < outputs / 8; group++) {
                    for (let col = 0; col < inputs; col++) {
                        for (let pair = 0; pair < 4; pair++) {
                            const at = offset + (group * 8 + pair * 2) * inputs + col;
                            output[((row + group) * 128 + col) * 4 + pair] = source[at] | (source[at + inputs] << 16);
                        }
                    }
                }
            }
            this._weightsTexture = new Texture(this.device, {
                name: 'NhtWeightsTexture',
                width: 128,
                height: 50,
                format: PIXELFORMAT_RGBA32U,
                mipmaps: false,
                minFilter: FILTER_NEAREST,
                magFilter: FILTER_NEAREST,
                levels: [output]
            });
        }
        return this._weightsTexture;
    }

    /**
     * Releases the GPU resources.
     */
    destroy() {
        this._geometryBuffer?.destroy();
        this._phaseBuffer?.destroy();
        this._weightsBuffer?.destroy();
        this._geometryTexture?.destroy();
        this._phaseTexture?.destroy();
        this._weightsTexture?.destroy();
        this._geometryBuffer = this._phaseBuffer = this._weightsBuffer = null;
        this._geometryTexture = this._phaseTexture = this._weightsTexture = null;
    }
}

export { GSplatNhtResource };
