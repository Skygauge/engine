import { Vec4 } from '../../core/math/vec4.js';
import { platform } from '../../core/platform.js';
import { BlendState } from '../../platform/graphics/blend-state.js';
import { DepthState } from '../../platform/graphics/depth-state.js';
import { RenderTarget } from '../../platform/graphics/render-target.js';
import { Texture } from '../../platform/graphics/texture.js';
import { UploadStream } from '../../platform/graphics/upload-stream.js';
import {
    ADDRESS_CLAMP_TO_EDGE, CULLFACE_NONE, FILTER_NEAREST, PIXELFORMAT_R32U, PIXELFORMAT_RGBA32F,
    PIXELFORMAT_RGBA32U, PIXELFORMAT_RGBA8, SEMANTIC_POSITION
} from '../../platform/graphics/constants.js';
import { drawQuadWithShader } from '../graphics/quad-render-utils.js';
import { ShaderUtils } from '../shader-lib/shader-utils.js';
import { gsplatNhtQuadVS, gsplatNhtFeaturesPS, gsplatNhtDensePS } from '../shader-lib/glsl/chunks/gsplat-nht/gsplat-nht.js';
import { GSplatNhtBinWorker } from './gsplat-nht-bin-worker.js';

/**
 * @import { GraphicsDevice } from '../../platform/graphics/graphics-device.js'
 * @import { GSplatNhtResource } from './gsplat-nht-resource.js'
 * @import { GSplatNhtView } from './gsplat-nht-instance.js'
 */

const DATA_WIDTH = 2048;
const TILE = 16;
const _viewport = new Vec4();

// the most helper workers projecting and listing the splats
const MAX_BIN_HELPERS = 16;

// the most views binned at once: the next view is projected while the last one is listed
const MAX_JOBS = 2;

const viewKey = view => JSON.stringify(view);

/**
 * Renders a native NHT resource on WebGL 2, which has no compute shaders: a worker bins the splats
 * into depth ordered tile lists, and fragment passes evaluate the harmonic features and the decoder a
 * band of rows at a time. The output matches the WebGPU renderer: an sRGB color texture and a texture
 * of optical depth and coverage, with rows stored top to bottom.
 *
 * @ignore
 */
class GSplatNhtRendererWebgl {
    /** @type {GraphicsDevice} */
    device;

    /** @type {GSplatNhtResource} */
    resource;

    /** @type {Texture|null} */
    colorTexture = null;

    /** @type {Texture|null} */
    auxTexture = null;

    /**
     * Width of the last drawn view, rendered in the top left of the textures.
     *
     * @type {number}
     */
    width = 0;

    /**
     * Height of the last drawn view.
     *
     * @type {number}
     */
    height = 0;

    /**
     * Whether views smaller than their target can be rendered (in the top left of textures of the
     * target size).
     *
     * @type {boolean}
     */
    supportsScaledView = true;

    _targetWidth = 0;

    _targetHeight = 0;

    bandRows = 0;

    /** @type {{visible: number, pairs: number, binMs: number, frame: number}} */
    stats = { visible: 0, pairs: 0, binMs: 0, frame: -1 };

    /**
     * Set when a binning result arrived that was not drawn yet.
     *
     * @type {boolean}
     */
    needsRedraw = false;

    /**
     * Called when a binning result arrives, so the application can schedule a frame.
     *
     * @type {Function|null}
     */
    onBinned = null;

    /**
     * The view drawn by the last {@link render}.
     *
     * @type {GSplatNhtView|null}
     */
    drawnView = null;

    _jobId = 0;

    /** @type {{id: number, view: GSplatNhtView, key: string}[]} */
    _inFlight = [];

    _queued = null;

    _result = null;

    /**
     * @param {GraphicsDevice} device - The graphics device.
     * @param {GSplatNhtResource} resource - The NHT resource.
     */
    constructor(device, resource) {
        this.device = device;
        this.resource = resource;

        const shader = (name, fragmentGLSL, outputs, defines) => ShaderUtils.createShader(device, {
            uniqueName: name,
            attributes: { vertex_position: SEMANTIC_POSITION },
            vertexGLSL: gsplatNhtQuadVS,
            fragmentGLSL,
            fragmentDefines: defines,
            fragmentOutputTypes: outputs
        });
        // the list entries hold the 4x4 pixel blocks of the screen boxes of the splats, in the bits
        // above a 24 bit id
        this._boxes = resource.data.count < 2 ** 24;
        this._featuresShader = shader('NhtFeaturesGL', gsplatNhtFeaturesPS, ['uvec4', 'uvec4', 'uvec4', 'vec4'], new Map(this._boxes ? [['TILE_BOXES', '']] : []));
        this._denseShaders = [[6, 0, 1, 0], [16, 16, 0, 0], [16, 32, 0, 0], [16, 48, 0, 1]].map(([inputs, row, first, final], i) => shader(
            `NhtDenseGL${i}`, gsplatNhtDensePS, final ? ['vec4', 'vec4'] : ['uvec4', 'uvec4', 'uvec4', 'uvec4'],
            new Map([['INPUT_GROUPS', inputs], ['WEIGHT_ROW', row], ...(first ? [['FIRST_LAYER', '']] : []), ...(final ? [['FINAL_LAYER', '']] : [])])
        ));

        const scope = device.scope;
        this._ids = {};
        for (const name of ['nhtEye', 'nhtRight', 'nhtDown', 'nhtForward', 'nhtOptics', 'nhtBand', 'nhtGeometry', 'nhtPhase',
            'nhtTiles', 'nhtWeights', 'nhtFeatures0', 'nhtFeatures1', 'nhtFeatures2',
            'nhtActivations0', 'nhtActivations1', 'nhtActivations2', 'nhtActivations3', 'nhtAuxBand']) {
            this._ids[name] = scope.resolve(name);
        }
        this._band = new Int32Array(4);

        // the tile lists, staged and uploaded row by row (only the rows in use)
        this._uploadStream = new UploadStream(device);
        this._staging = new Uint32Array(0);

        // the binning worker, with its own copy of the geometry, and its helpers
        const source = `(${GSplatNhtBinWorker.toString()})(self)`;
        if (platform.environment === 'browser') {
            this._worker = new Worker(URL.createObjectURL(new Blob([source], { type: 'application/javascript' })));
            this._worker.addEventListener('message', message => this._onBinned(message.data));
            const geometry = this.resource.data.geometry.slice();
            const workers = Math.max(1, Math.min(MAX_BIN_HELPERS, (navigator.hardwareConcurrency ?? 4) - 2));
            this._worker.postMessage({ type: 'init', geometry: geometry.buffer, source, workers, boxes: this._boxes }, [geometry.buffer]);
        }
    }

    destroy() {
        this._worker?.terminate();
        this._worker = null;
        this._destroyTargets();
        this.colorTexture?.destroy();
        this.auxTexture?.destroy();
        this._tiles?.destroy();
        this._uploadStream.destroy();
        this._featuresShader.destroy();
        this._denseShaders.forEach(s => s.destroy());
    }

    _destroyTargets() {
        for (const rt of this._targets ?? []) rt.destroy();
        for (const t of [...(this._latent ?? []), ...(this._hidden ?? []).flat(), this._auxBand]) t?.destroy();
        this._targets = null;
        this._latent = null;
        this._hidden = null;
        this._auxBand = null;
    }

    /**
     * @param {string} name - Debug name.
     * @param {number} width - Width.
     * @param {number} height - Height.
     * @param {number} format - Pixel format.
     * @returns {Texture} A texture usable as a render target.
     * @private
     */
    _texture(name, width, height, format) {
        return new Texture(this.device, {
            name,
            width,
            height,
            format,
            mipmaps: false,
            minFilter: FILTER_NEAREST,
            magFilter: FILTER_NEAREST,
            addressU: ADDRESS_CLAMP_TO_EDGE,
            addressV: ADDRESS_CLAMP_TO_EDGE
        });
    }

    _ensureSize(width, height) {
        if (width === this._targetWidth && height === this._targetHeight) return;
        this._targetWidth = width;
        this._targetHeight = height;
        const limit = this.device.maxTextureSize;
        this.bandRows = Math.min(32, height, Math.floor(limit / 16), Math.floor(16 * 2 ** 20 / (width * 256)));
        this._destroyTargets();
        this.colorTexture?.destroy();
        this.auxTexture?.destroy();
        const rows = this.bandRows;
        this._latent = [0, 1, 2].map(i => this._texture(`NhtLatent${i}`, width, rows, PIXELFORMAT_RGBA32U));
        this._auxBand = this._texture('NhtAuxBand', width, rows, PIXELFORMAT_RGBA32F);
        // the activations of the hidden layers: pixel x in texture x % 4, column x / 4
        const hiddenWidth = Math.ceil(width / 4);
        this._hidden = [0, 1].map(i => [0, 1, 2, 3].map(q => this._texture(`NhtHidden${i}_${q}`, hiddenWidth, rows * 16, PIXELFORMAT_RGBA32U)));
        this.colorTexture = this._texture('NhtColor', width, height, PIXELFORMAT_RGBA8);
        this.auxTexture = this._texture('NhtDepthCoverage', width, height, PIXELFORMAT_RGBA32F);
        const target = colorBuffers => new RenderTarget({ colorBuffers, depth: false });
        this._targets = [
            target([...this._latent, this._auxBand]),
            target(this._hidden[0]),
            target(this._hidden[1]),
            target([this.colorTexture, this.auxTexture])
        ];
    }

    /**
     * True when the last requested view was binned and drawn.
     *
     * @type {boolean}
     */
    get complete() {
        return !this.needsRedraw && !this._inFlight.length && !this._queued && !!this._result;
    }

    _onBinned(message) {
        if (!this._worker) return;
        const index = this._inFlight.findIndex(job => job.id === message.id);
        const job = this._inFlight[index];
        if (index >= 0) this._inFlight.splice(index, 1);
        if (job && !(this._result?.id > job.id)) {
            this._result = { id: job.id, view: job.view, key: job.key, header: message.header, parts: message.parts, length: message.length, tilesX: message.tilesX };
            this.stats.visible = message.visible;
            this.stats.pairs = message.pairs;
            this.stats.binMs = message.binMs;
            this.needsRedraw = true;
        }
        if (this._queued) {
            const next = this._queued;
            this._queued = null;
            this._post(next);
        }
        this.onBinned?.();
    }

    _post(view) {
        const resource = this.resource;
        const job = { id: ++this._jobId, view, key: viewKey(view) };
        this._inFlight.push(job);
        const raster = resource.raster;
        this._worker.postMessage({ type: 'bin', id: job.id, view: { ...view, near: raster.near, far: raster.far, minRadius: view.minRadius ?? 0 } });
    }

    _uploadTiles({ header, parts, length }) {
        const rows = Math.max(1, Math.ceil(length / DATA_WIDTH));
        if (!this._tiles || this._tiles.height < rows) {
            // grow with a margin, so views listing a few more splats keep the texture
            this._tiles?.destroy();
            this._tiles = this._texture('NhtTiles', DATA_WIDTH, Math.ceil(rows * 1.25), PIXELFORMAT_R32U);
            this._staging = new Uint32Array(this._tiles.width * this._tiles.height);
        }
        const staging = this._staging;
        staging.set(header);
        for (const part of parts) staging.set(part.data, part.offset);
        staging.fill(0, length, rows * DATA_WIDTH);
        this._uploadStream.upload(staging, this._tiles, 0, rows * DATA_WIDTH);
    }

    /**
     * Renders the resource for a view. The splats are binned asynchronously, so a new view draws once
     * its tile lists arrive. Until then the last binned view is drawn.
     *
     * @param {GSplatNhtView} view - The view to render.
     * @returns {boolean} True when the requested view was drawn.
     */
    render(view) {
        const key = viewKey(view);
        const result = this._result;
        if (result?.key === key) {
            this._queued = null;
        } else {
            if (this._inFlight.some(job => job.key === key)) {
                this._queued = null;
            } else if (this._inFlight.length >= MAX_JOBS) {
                this._queued = view;
            } else if (this._worker) {
                this._post(view);
            }
        }
        if (!result || !this.needsRedraw && result.key !== key) {
            return false;
        }
        this.needsRedraw = false;
        this._draw(result);
        this.drawnView = result.view;
        this.stats.frame++;
        return result.key === key;
    }

    _setActivations(textures) {
        const ids = this._ids;
        ids.nhtActivations0.setValue(textures[0]);
        ids.nhtActivations1.setValue(textures[1]);
        ids.nhtActivations2.setValue(textures[2]);
        ids.nhtActivations3.setValue(textures[3]);
    }

    _draw(result) {
        const device = this.device;
        const { view, tilesX } = result;
        const { width, height } = view;
        this._ensureSize(Math.max(width, view.targetWidth ?? 0), Math.max(height, view.targetHeight ?? 0));
        this.width = width;
        this.height = height;
        this._uploadTiles(result);
        const ids = this._ids;
        const resource = this.resource;
        ids.nhtEye.setValue(view.eye);
        ids.nhtRight.setValue(view.right);
        ids.nhtDown.setValue(view.down);
        ids.nhtForward.setValue(view.forward);
        ids.nhtOptics.setValue(view.optics);
        ids.nhtGeometry.setValue(resource.geometryTexture);
        ids.nhtPhase.setValue(resource.phaseTexture);
        ids.nhtTiles.setValue(this._tiles);
        ids.nhtWeights.setValue(resource.weightsTexture);

        device.setBlendState(BlendState.NOBLEND);
        device.setDepthState(DepthState.NODEPTH);
        device.setCullMode(CULLFACE_NONE);

        const rowsMax = this.bandRows;
        const [features, hidden0, hidden1, output] = this._targets;
        for (let y = 0; y < height; y += rowsMax) {
            const rows = Math.min(rowsMax, height - y);
            const band = this._band;
            band[0] = width;
            band[1] = rows;
            band[2] = tilesX;
            band[3] = y;
            ids.nhtBand.setValue(band);

            drawQuadWithShader(device, features, this._featuresShader, _viewport.set(0, 0, width, rows), undefined, 'NhtFeatures');

            ids.nhtFeatures0.setValue(this._latent[0]);
            ids.nhtFeatures1.setValue(this._latent[1]);
            ids.nhtFeatures2.setValue(this._latent[2]);
            const hiddenWidth = Math.ceil(width / 4);
            drawQuadWithShader(device, hidden0, this._denseShaders[0], _viewport.set(0, 0, hiddenWidth, rows * 16), undefined, 'NhtDense0');
            this._setActivations(this._hidden[0]);
            drawQuadWithShader(device, hidden1, this._denseShaders[1], _viewport.set(0, 0, hiddenWidth, rows * 16), undefined, 'NhtDense1');
            this._setActivations(this._hidden[1]);
            drawQuadWithShader(device, hidden0, this._denseShaders[2], _viewport.set(0, 0, hiddenWidth, rows * 16), undefined, 'NhtDense2');
            this._setActivations(this._hidden[0]);
            ids.nhtAuxBand.setValue(this._auxBand);
            drawQuadWithShader(device, output, this._denseShaders[3], _viewport.set(0, y, width, rows), undefined, 'NhtDense3');
        }
    }
}

export { GSplatNhtRendererWebgl, TILE as NHT_TILE };
