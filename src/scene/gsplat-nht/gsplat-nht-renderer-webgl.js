import { Vec4 } from '../../core/math/vec4.js';
import { platform } from '../../core/platform.js';
import { BlendState } from '../../platform/graphics/blend-state.js';
import { DepthState } from '../../platform/graphics/depth-state.js';
import { RenderTarget } from '../../platform/graphics/render-target.js';
import { Texture } from '../../platform/graphics/texture.js';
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

    width = 0;

    height = 0;

    /**
     * Whether views smaller than their target can be rendered: no, the WebGL 2 renderer renders at
     * full resolution.
     *
     * @type {boolean}
     */
    supportsScaledView = false;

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

    _inFlight = null;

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
        this._featuresShader = shader('NhtFeaturesGL', gsplatNhtFeaturesPS, ['uvec4', 'uvec4', 'uvec4', 'vec4']);
        this._denseShaders = [[6, 0, 1, 0], [16, 16, 0, 0], [16, 32, 0, 0], [16, 48, 0, 1]].map(([inputs, row, first, final], i) => shader(
            `NhtDenseGL${i}`, gsplatNhtDensePS, final ? ['vec4', 'vec4'] : ['uvec4'],
            new Map([['INPUT_GROUPS', inputs], ['WEIGHT_ROW', row], ...(first ? [['FIRST_LAYER', '']] : []), ...(final ? [['FINAL_LAYER', '']] : [])])
        ));

        const scope = device.scope;
        this._ids = {};
        for (const name of ['nhtEye', 'nhtRight', 'nhtDown', 'nhtForward', 'nhtOptics', 'nhtBand', 'nhtGeometry', 'nhtPhase',
            'nhtTiles', 'nhtWeights', 'nhtFeatures0', 'nhtFeatures1', 'nhtFeatures2', 'nhtActivations', 'nhtAuxBand']) {
            this._ids[name] = scope.resolve(name);
        }
        this._band = new Int32Array(4);

        // the binning worker, with its own copy of the geometry
        const source = `(${GSplatNhtBinWorker.toString()})(self)`;
        if (platform.environment === 'browser') {
            this._worker = new Worker(URL.createObjectURL(new Blob([source], { type: 'application/javascript' })));
            this._worker.addEventListener('message', message => this._onBinned(message.data));
            const geometry = this.resource.data.geometry.slice();
            this._worker.postMessage({ geometry: geometry.buffer }, [geometry.buffer]);
        }
    }

    destroy() {
        this._worker?.terminate();
        this._worker = null;
        this._destroyTargets();
        this.colorTexture?.destroy();
        this.auxTexture?.destroy();
        this._tiles?.destroy();
        this._featuresShader.destroy();
        this._denseShaders.forEach(s => s.destroy());
    }

    _destroyTargets() {
        for (const rt of this._targets ?? []) rt.destroy();
        for (const t of [...(this._latent ?? []), ...(this._hidden ?? []), this._auxBand]) t?.destroy();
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
        if (width === this.width && height === this.height) return;
        this.width = width;
        this.height = height;
        const limit = this.device.maxTextureSize;
        this.bandRows = Math.min(64, height, Math.floor(limit / 16), Math.floor(16 * 2 ** 20 / (width * 256)));
        this._destroyTargets();
        this.colorTexture?.destroy();
        this.auxTexture?.destroy();
        const rows = this.bandRows;
        this._latent = [0, 1, 2].map(i => this._texture(`NhtLatent${i}`, width, rows, PIXELFORMAT_RGBA32U));
        this._auxBand = this._texture('NhtAuxBand', width, rows, PIXELFORMAT_RGBA32F);
        this._hidden = [0, 1].map(i => this._texture(`NhtHidden${i}`, width, rows * 16, PIXELFORMAT_RGBA32U));
        this.colorTexture = this._texture('NhtColor', width, height, PIXELFORMAT_RGBA8);
        this.auxTexture = this._texture('NhtDepthCoverage', width, height, PIXELFORMAT_RGBA32F);
        const target = colorBuffers => new RenderTarget({ colorBuffers, depth: false });
        this._targets = [
            target([...this._latent, this._auxBand]),
            target([this._hidden[0]]),
            target([this._hidden[1]]),
            target([this.colorTexture, this.auxTexture])
        ];
    }

    /**
     * True when the last requested view was binned and drawn.
     *
     * @type {boolean}
     */
    get complete() {
        return !this.needsRedraw && !this._inFlight && !this._queued && !!this._result;
    }

    _onBinned(message) {
        if (!this._worker) return;
        const job = this._inFlight;
        this._inFlight = null;
        if (job && job.id === message.id) {
            this._result = { view: job.view, key: job.key, data: new Uint32Array(message.data), tilesX: message.tilesX };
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
        this._inFlight = job;
        const raster = resource.raster;
        this._worker.postMessage({ id: job.id, view: { ...view, near: raster.near, far: raster.far, minRadius: view.minRadius ?? 0 } });
    }

    _uploadTiles(data) {
        const rows = Math.ceil(data.length / DATA_WIDTH);
        if (!this._tiles || this._tiles.height < rows) {
            this._tiles?.destroy();
            this._tiles = this._texture('NhtTiles', DATA_WIDTH, Math.max(rows, 1), PIXELFORMAT_R32U);
        }
        const tex = this._tiles;
        const target = tex.lock();
        target.set(data);
        target.fill(0, data.length);
        tex.unlock();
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
        if (!result || result.key !== key) {
            if (this._inFlight) {
                if (this._inFlight.key !== key) this._queued = view;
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

    _draw(result) {
        const device = this.device;
        const { view, data, tilesX } = result;
        const { width, height } = view;
        this._ensureSize(width, height);
        this._uploadTiles(data);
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
            drawQuadWithShader(device, hidden0, this._denseShaders[0], _viewport.set(0, 0, width, rows * 16), undefined, 'NhtDense0');
            ids.nhtActivations.setValue(this._hidden[0]);
            drawQuadWithShader(device, hidden1, this._denseShaders[1], _viewport.set(0, 0, width, rows * 16), undefined, 'NhtDense1');
            ids.nhtActivations.setValue(this._hidden[1]);
            drawQuadWithShader(device, hidden0, this._denseShaders[2], _viewport.set(0, 0, width, rows * 16), undefined, 'NhtDense2');
            ids.nhtActivations.setValue(this._hidden[0]);
            ids.nhtAuxBand.setValue(this._auxBand);
            drawQuadWithShader(device, output, this._denseShaders[3], _viewport.set(0, y, width, rows), undefined, 'NhtDense3');
        }
    }
}

export { GSplatNhtRendererWebgl, TILE as NHT_TILE };
