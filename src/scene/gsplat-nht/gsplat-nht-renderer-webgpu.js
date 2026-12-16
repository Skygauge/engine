import { Debug, DebugHelper } from '../../core/debug.js';
import { Compute } from '../../platform/graphics/compute.js';
import { Shader } from '../../platform/graphics/shader.js';
import { StorageBuffer } from '../../platform/graphics/storage-buffer.js';
import { Texture } from '../../platform/graphics/texture.js';
import {
    BUFFERUSAGE_COPY_DST, BUFFERUSAGE_COPY_SRC, FILTER_NEAREST, ADDRESS_CLAMP_TO_EDGE,
    PIXELFORMAT_RGBA32F, PIXELFORMAT_RGBA8, SHADERLANGUAGE_WGSL
} from '../../platform/graphics/constants.js';
import { RADIX_SORT_PORTABLE } from '../constants.js';
import { ComputeRadixSort } from '../graphics/radix-sort/compute-radix-sort.js';
import { PrefixSumKernel } from '../graphics/prefix-sum-kernel.js';
import {
    computeGsplatNhtProjectSource, computeGsplatNhtCountSource, computeGsplatNhtEmitSource,
    computeGsplatNhtArgsSource, computeGsplatNhtClearSource, computeGsplatNhtRangesSource,
    computeGsplatNhtRasterSource, computeGsplatNhtWeightsSource, computeGsplatNhtDecodeSource
} from '../shader-lib/wgsl/chunks/gsplat-nht/compute-gsplat-nht.js';

/**
 * @import { GraphicsDevice } from '../../platform/graphics/graphics-device.js'
 * @import { GSplatNhtResource } from './gsplat-nht-resource.js'
 * @import { GSplatNhtView } from './gsplat-nht-instance.js'
 */

const TILE = 16;

// Upper bound of the bytes of a feature buffer, which bounds the rows of a band.
const STAGE_BYTES = 64 * 1024 * 1024;

// Bytes of the features stored per pixel: 34 FP16 values (the other 14 decoder inputs are constant).
const FEATURE_BYTES = 68;

// FP16 decoder weights (words) and their FP32 copy (values).
const WEIGHT_WORDS = 20480;

/**
 * Renders a native NHT resource for a view using the WebGPU compute pipeline: projection and
 * culling, a stable depth sort, tile binning with a stable tile sort, a tiled raster of the harmonic
 * features and the decoder. The output is an sRGB color texture and an auxiliary texture holding the
 * optical depth and the coverage of each pixel.
 *
 * @ignore
 */
class GSplatNhtRendererWebgpu {
    /** @type {GraphicsDevice} */
    device;

    /** @type {GSplatNhtResource} */
    resource;

    /** @type {Texture|null} */
    colorTexture = null;

    /** @type {Texture|null} */
    auxTexture = null;

    /**
     * Counters of the last frame read back from the GPU: visible splats, tile entries.
     *
     * @type {{visible: number, pairs: number, capacity: number, frame: number}}
     */
    stats = { visible: 0, pairs: 0, capacity: 0, frame: 0 };

    /**
     * Width of the last rendered view in pixels. It may be smaller than the textures, which are
     * sized for the target: a scaled view is rendered into their top left corner.
     *
     * @type {number}
     */
    width = 0;

    /**
     * Height of the last rendered view in pixels.
     *
     * @type {number}
     */
    height = 0;

    /**
     * Whether views smaller than their target can be rendered (see {@link GSplatNhtView}).
     *
     * @type {boolean}
     */
    supportsScaledView = true;

    /** @type {number} */
    _targetWidth = 0;

    /** @type {number} */
    _targetHeight = 0;

    /** @type {number} */
    bandRows = 0;

    /** @type {number} */
    pairCapacity = 0;

    /** @type {boolean} */
    _statsPending = false;

    /** @type {number} */
    _frame = 0;

    /** @type {boolean} */
    _destroyed = false;

    /**
     * Set when the tile entry capacity was exceeded, requesting a new render at the grown capacity.
     *
     * @type {boolean}
     */
    needsRedraw = false;

    /**
     * @param {GraphicsDevice} device - The graphics device.
     * @param {GSplatNhtResource} resource - The NHT resource.
     */
    constructor(device, resource) {
        Debug.assert(device.supportsCompute, 'GSplatNhtRendererWebgpu requires compute shader support');
        this.device = device;
        this.resource = resource;
        const count = resource.count;

        // pixels of a decoder tile: the largest whose activations (128 FP32 values per pixel) and
        // staged weights (8 KB) fit the workgroup memory of the device (16 KB is always available)
        const workgroupBytes = device.limits.maxComputeWorkgroupStorageSize || 16384;
        this._decodeTile = [64, 32, 16].find(tile => tile * 512 + 8192 <= workgroupBytes) ?? 16;
        // the masks of the inputs skipped for the tile take 32 bytes more
        const decodeDefines = new Map([['{TILE_PX}', String(this._decodeTile)]]);
        if (this._decodeTile * 512 + 8192 + 32 <= workgroupBytes) decodeDefines.set('NHT_SPARSE', '');

        const shader = (name, cshader, cdefines) => new Shader(device, {
            name, shaderLanguage: SHADERLANGUAGE_WGSL, cshader, cdefines
        });
        this._shaders = {
            project: shader('NhtProject', computeGsplatNhtProjectSource),
            count: shader('NhtCount', computeGsplatNhtCountSource),
            emit: shader('NhtEmit', computeGsplatNhtEmitSource),
            args: shader('NhtArgs', computeGsplatNhtArgsSource),
            clear: shader('NhtClear', computeGsplatNhtClearSource),
            ranges: shader('NhtRanges', computeGsplatNhtRangesSource),
            raster: shader('NhtRaster', computeGsplatNhtRasterSource),
            weights: shader('NhtWeights', computeGsplatNhtWeightsSource),
            decode: shader('NhtDecode', computeGsplatNhtDecodeSource, decodeDefines)
        };

        this._project = new Compute(device, this._shaders.project, 'NhtProject');
        this._count = new Compute(device, this._shaders.count, 'NhtCount');
        this._emit = new Compute(device, this._shaders.emit, 'NhtEmit');
        this._args = new Compute(device, this._shaders.args, 'NhtArgs');
        this._clear = new Compute(device, this._shaders.clear, 'NhtClear');
        this._ranges = new Compute(device, this._shaders.ranges, 'NhtRanges');

        // the decoder weights in FP32, converted once on the first frame
        this.weightsF32 = new StorageBuffer(device, WEIGHT_WORDS * 8);
        this._weights = new Compute(device, this._shaders.weights, 'NhtWeights');
        this._weightsReady = false;

        /** @type {Array<{raster: Compute, decode: Compute, band: Uint32Array, dims: Uint32Array}>} */
        this._bands = [];

        // per-splat buffers
        const usage = BUFFERUSAGE_COPY_SRC | BUFFERUSAGE_COPY_DST;
        this.sortKeys = new StorageBuffer(device, count * 4, usage);
        this.tileRects = new StorageBuffer(device, count * 8, usage);
        this.tileCounts = new StorageBuffer(device, (count + 1) * 4, usage);
        this.statsBuffer = new StorageBuffer(device, 16, usage);
        this.pairCount = new StorageBuffer(device, 16, usage);
        DebugHelper.setName(this.sortKeys, 'NhtSortKeys');
        DebugHelper.setName(this.tileRects, 'NhtTileRects');
        DebugHelper.setName(this.tileCounts, 'NhtTileCounts');

        // stable sorts: the depth sort keeps the index order of equal depths, and the tile sort keeps
        // the depth order of the entries of each tile
        this.depthSort = new ComputeRadixSort(device, { kind: RADIX_SORT_PORTABLE });
        this.tileSort = new ComputeRadixSort(device, { kind: RADIX_SORT_PORTABLE, indirect: true });
        this.prefixSum = new PrefixSumKernel(device);

        // camera uniforms, shared by the projection and the raster passes
        this._eye = new Float32Array(3);
        this._right = new Float32Array(3);
        this._down = new Float32Array(3);
        this._forward = new Float32Array(3);
        this._optics = new Float32Array(4);
        this._image = new Uint32Array(4);
        this._cull = new Float32Array(4);

        this._ensurePairCapacity(Math.max(4 * 1024 * 1024, count * 4));
    }

    destroy() {
        this._destroyed = true;
        const destroyCompute = c => c?.destroy();
        [this._project, this._count, this._emit, this._args, this._clear, this._ranges, this._weights].forEach(destroyCompute);
        for (const band of this._bands) {
            band.raster.destroy();
            band.decode.destroy();
        }
        this._bands.length = 0;
        const s = this._shaders;
        [s.project, s.count, s.emit, s.args, s.clear, s.ranges, s.raster, s.weights, s.decode].forEach(sh => sh.destroy());
        [this.sortKeys, this.tileRects, this.tileCounts, this.statsBuffer, this.pairCount, this.pairKeys, this.pairIds,
            this.tileRanges, this.stage0, this.stage1, this.weightsF32].forEach(b => b?.destroy());
        this.colorTexture?.destroy();
        this.auxTexture?.destroy();
        this.depthSort.destroy();
        this.tileSort.destroy();
        this.prefixSum.destroy();
    }

    /**
     * @param {number} capacity - The number of tile entries to hold.
     * @private
     */
    _ensurePairCapacity(capacity) {
        if (capacity <= this.pairCapacity) return;
        this.pairKeys?.destroy();
        this.pairIds?.destroy();
        const usage = BUFFERUSAGE_COPY_SRC | BUFFERUSAGE_COPY_DST;
        this.pairKeys = new StorageBuffer(this.device, capacity * 4, usage);
        this.pairIds = new StorageBuffer(this.device, capacity * 4, usage);
        DebugHelper.setName(this.pairKeys, 'NhtPairKeys');
        DebugHelper.setName(this.pairIds, 'NhtPairIds');
        this.pairCapacity = capacity;
        this.tileSort.capacity = capacity;
    }

    /**
     * Sizes the textures and buffers for a target, which a view up to its size renders into.
     *
     * @param {number} width - The target width in pixels.
     * @param {number} height - The target height in pixels.
     * @private
     */
    _ensureSize(width, height) {
        if (width === this._targetWidth && height === this._targetHeight) return;
        const device = this.device;
        this._targetWidth = width;
        this._targetHeight = height;
        const tilesX = Math.ceil(width / TILE);
        const tilesY = Math.ceil(height / TILE);

        this.colorTexture?.destroy();
        this.auxTexture?.destroy();
        const textureOptions = {
            width,
            height,
            mipmaps: false,
            storage: true,
            minFilter: FILTER_NEAREST,
            magFilter: FILTER_NEAREST,
            addressU: ADDRESS_CLAMP_TO_EDGE,
            addressV: ADDRESS_CLAMP_TO_EDGE
        };
        this.colorTexture = new Texture(device, { ...textureOptions, name: 'NhtColor', format: PIXELFORMAT_RGBA8 });
        this.auxTexture = new Texture(device, { ...textureOptions, name: 'NhtDepthCoverage', format: PIXELFORMAT_RGBA32F });

        this.tileRanges?.destroy();
        this.tileRanges = new StorageBuffer(device, tilesX * tilesY * 8, BUFFERUSAGE_COPY_DST);

        // band rows: a multiple of the tile size, bounded by the feature buffer size. Two feature
        // buffers alternate between the bands, so the raster of a band can overlap the decoder of
        // the previous one
        const maxBinding = device.limits.maxStorageBufferBindingSize || 128 * 1024 * 1024;
        const stageBytes = Math.min(STAGE_BYTES, maxBinding);
        let rows = Math.floor(stageBytes / (width * FEATURE_BYTES));
        rows = Math.max(TILE, Math.floor(rows / TILE) * TILE);
        this.bandRows = Math.min(rows, tilesY * TILE);
        this.stage0?.destroy();
        this.stage1?.destroy();
        this.stage0 = new StorageBuffer(device, width * this.bandRows * FEATURE_BYTES);
        this.stage1 = this.bandRows < height ? new StorageBuffer(device, width * this.bandRows * FEATURE_BYTES) : null;
        for (const band of this._bands) {
            band.raster.destroy();
            band.decode.destroy();
        }
        this._bands.length = 0;
    }

    /**
     * @param {number} index - Band index.
     * @returns {{raster: Compute, decode: Compute, band: Uint32Array, dims: Uint32Array}} The band computes.
     * @private
     */
    _getBand(index) {
        let band = this._bands[index];
        if (!band) {
            const device = this.device;
            band = {
                raster: new Compute(device, this._shaders.raster, `NhtRaster${index}`),
                decode: new Compute(device, this._shaders.decode, `NhtDecode${index}`),
                band: new Uint32Array(4),
                dims: new Uint32Array(4)
            };
            this._bands[index] = band;
        }
        return band;
    }

    /**
     * Renders the resource for a view.
     *
     * @param {GSplatNhtView} view - The view to render.
     */
    render(view) {
        const device = this.device;
        const resource = this.resource;
        const count = resource.count;
        const { width, height } = view;
        this._ensureSize(Math.max(width, view.targetWidth ?? 0), Math.max(height, view.targetHeight ?? 0));
        this.width = width;
        this.height = height;
        this.needsRedraw = false;

        const tilesX = Math.ceil(width / TILE);
        const tilesY = Math.ceil(height / TILE);
        const tiles = tilesX * tilesY;

        this._eye.set(view.eye);
        this._right.set(view.right);
        this._down.set(view.down);
        this._forward.set(view.forward);
        this._optics.set(view.optics);
        this._image[0] = width;
        this._image[1] = height;
        this._image[2] = tilesX;
        this._image[3] = tilesY;
        this._cull[0] = resource.raster.near;
        this._cull[1] = resource.raster.far;
        this._cull[2] = view.minRadius ?? 0;

        const setCamera = (compute) => {
            compute.setParameter('nhtEye', this._eye);
            compute.setParameter('nhtRight', this._right);
            compute.setParameter('nhtDown', this._down);
            compute.setParameter('nhtForward', this._forward);
            compute.setParameter('nhtOptics', this._optics);
            compute.setParameter('nhtImage', this._image);
        };

        // reset the counters
        this.statsBuffer.clear();

        // 1. project, cull, sort keys and tile rectangles
        const project = this._project;
        setCamera(project);
        project.setParameter('nhtCull', this._cull);
        project.setParameter('geometry', resource.geometryBuffer);
        project.setParameter('sortKeys', this.sortKeys);
        project.setParameter('tileRects', this.tileRects);
        project.setParameter('nhtStats', this.statsBuffer);
        project.setupDispatchThreads(count);
        device.computeDispatch([project], 'NhtProject');

        // 2. stable depth sort, culled splats sort to the end with the largest key
        const sortedIds = this.depthSort.sort(this.sortKeys, count, 32);

        // 3. tile counts in depth order, and their prefix sum
        const countCompute = this._count;
        countCompute.setParameter('nhtCount', count);
        countCompute.setParameter('sortedIds', sortedIds);
        countCompute.setParameter('tileRects', this.tileRects);
        countCompute.setParameter('tileCounts', this.tileCounts);
        countCompute.setupDispatchThreads(count);
        device.computeDispatch([countCompute], 'NhtCount');
        this.prefixSum.resize(this.tileCounts, count + 1);
        this.prefixSum.dispatch(device, 0);

        // 4. emit the tile entries
        const emit = this._emit;
        emit.setParameter('nhtImage', this._image);
        emit.setParameter('nhtCapacity', this.pairCapacity);
        emit.setParameter('sortedIds', sortedIds);
        emit.setParameter('tileRects', this.tileRects);
        emit.setParameter('tileCounts', this.tileCounts);
        emit.setParameter('pairKeys', this.pairKeys);
        emit.setParameter('pairIds', this.pairIds);
        emit.setupDispatchThreads(count);

        // 5. entry count and indirect arguments of the tile sort and the range pass
        const sortInfo = this.tileSort.prepareIndirect();
        const sortSlot = device.getIndirectDispatchSlot(sortInfo[0]);
        const rangeSlot = device.getIndirectDispatchSlot(1);
        const args = this._args;
        args.setParameter('nhtCount', count);
        args.setParameter('nhtCapacity', this.pairCapacity);
        args.setParameter('nhtSortSlot', sortSlot);
        args.setParameter('nhtRangeSlot', rangeSlot);
        args.setParameter('nhtSortInfo', sortInfo);
        args.setParameter('tileCounts', this.tileCounts);
        args.setParameter('pairCount', this.pairCount);
        args.setParameter('nhtStats', this.statsBuffer);
        args.setParameter('indirectDispatchArgs', device.indirectDispatchBuffer);
        args.setupDispatch(1, 1, 1);

        // clear the tile ranges
        const clear = this._clear;
        clear.setParameter('tileRanges', this.tileRanges);
        clear.setupDispatchThreads(tiles);
        device.computeDispatch([emit, args, clear], 'NhtEmit');

        // 6. stable sort of the entries by tile
        const radix = this.tileSort.radixBits;
        const tileBits = Math.max(radix, Math.ceil(Math.ceil(Math.log2(tiles + 1)) / radix) * radix);
        const sortedPairIds = this.tileSort.sortIndirect(this.pairKeys, this.pairCapacity, tileBits, sortSlot, this.pairCount, this.pairIds);
        const sortedTiles = this.tileSort.sortedKeys;

        // 7. tile ranges
        const ranges = this._ranges;
        ranges.setParameter('pairCount', this.pairCount);
        ranges.setParameter('sortedTiles', sortedTiles);
        ranges.setParameter('tileRanges', this.tileRanges);
        ranges.setupIndirectDispatch(rangeSlot);
        device.computeDispatch([ranges], 'NhtRanges');

        // 8. per band: tiled raster of the features, then the decoder and the color encoding
        if (!this._weightsReady) {
            const weights = this._weights;
            weights.setParameter('weights', resource.weightsBuffer);
            weights.setParameter('weightsF32', this.weightsF32);
            weights.setupDispatch(WEIGHT_WORDS / 64, 1, 1);
            device.computeDispatch([weights], 'NhtWeights');
            this._weightsReady = true;
        }
        const rows = this.bandRows;
        const bandCount = Math.ceil(height / rows);
        for (let b = 0; b < bandCount; b++) {
            const features = b % 2 === 0 ? this.stage0 : this.stage1;
            const band = this._getBand(b);
            const y = b * rows;
            const bandRows = Math.min(rows, height - y);
            band.band[0] = y;
            band.band[1] = bandRows;
            band.band[2] = y / TILE;
            band.dims[0] = width;
            band.dims[1] = bandRows;
            band.dims[2] = y;
            band.dims[3] = 0;

            const raster = band.raster;
            setCamera(raster);
            raster.setParameter('nhtBand', band.band);
            raster.setParameter('geometry', resource.geometryBuffer);
            raster.setParameter('phase', resource.phaseBuffer);
            raster.setParameter('tileRanges', this.tileRanges);
            raster.setParameter('tileIds', sortedPairIds);
            raster.setParameter('features', features);
            raster.setParameter('nhtAux', this.auxTexture);
            raster.setupDispatch(tilesX, Math.ceil(bandRows / TILE), 1);
            device.computeDispatch([raster], 'NhtRaster');

            // blocks of 8 pixels wide
            const pixelTiles = Math.ceil(width / 8) * Math.ceil(bandRows / (this._decodeTile / 8));
            const tilesXGroups = Math.min(pixelTiles, 65535);
            const tilesYGroups = Math.ceil(pixelTiles / 65535);
            const decode = band.decode;
            decode.setParameter('nhtDense', band.dims);
            decode.setParameter('features', features);
            decode.setParameter('weightsF32', this.weightsF32);
            decode.setParameter('nhtColor', this.colorTexture);
            decode.setupDispatch(tilesXGroups, tilesYGroups, 1);
            device.computeDispatch([decode], 'NhtDecode');
        }

        this._frame++;
        this._readStats();
    }

    /**
     * Reads the counters back without stalling, growing the tile entry capacity when it was
     * exceeded.
     *
     * @private
     */
    _readStats() {
        if (this._statsPending) return;
        this._statsPending = true;
        const frame = this._frame;
        this.statsBuffer.read(0, 8).then((data) => {
            this._statsPending = false;
            if (this._destroyed) return;
            const words = new Uint32Array(data.buffer, data.byteOffset, 2);
            this.stats.visible = words[0];
            this.stats.pairs = words[1];
            this.stats.frame = frame;
            this.stats.capacity = this.pairCapacity;
            if (words[1] > this.pairCapacity) {
                let capacity = this.pairCapacity;
                while (capacity < words[1]) capacity *= 2;
                this._ensurePairCapacity(capacity);
                this.needsRedraw = true;
            } else if (frame !== this._frame) {
                // a newer frame rendered while reading: read its counters
                this._readStats();
            }
        });
    }

    /**
     * True when the counters of the last rendered frame were read back and its tile entries fit
     * the capacity, so the frame is complete.
     *
     * @type {boolean}
     */
    get complete() {
        return !this.needsRedraw && this.stats.frame === this._frame;
    }
}

export { GSplatNhtRendererWebgpu };
