import { Mat4 } from '../../core/math/mat4.js';
import { now } from '../../core/time.js';
import { Vec3 } from '../../core/math/vec3.js';
import { CULLFACE_NONE, SEMANTIC_POSITION, FUNC_LESSEQUAL } from '../../platform/graphics/constants.js';
import { BLEND_NONE } from '../constants.js';
import { ShaderMaterial } from '../materials/shader-material.js';
import { Mesh } from '../mesh.js';
import { MeshInstance } from '../mesh-instance.js';
import { GSplatNhtRendererWebgpu } from './gsplat-nht-renderer-webgpu.js';
import { GSplatNhtRendererWebgl } from './gsplat-nht-renderer-webgl.js';
import { gsplatNhtCompositeVS as compositeVSGLSL, gsplatNhtCompositePS as compositePSGLSL } from '../shader-lib/glsl/chunks/gsplat-nht/gsplat-nht-composite.js';
import { gsplatNhtCompositeVS as compositeVSWGSL, gsplatNhtCompositePS as compositePSWGSL } from '../shader-lib/wgsl/chunks/gsplat-nht/gsplat-nht-composite.js';

/**
 * @import { Camera } from '../camera.js'
 * @import { GraphNode } from '../graph-node.js'
 * @import { GSplatNhtResource } from './gsplat-nht-resource.js'
 */

/**
 * A pinhole view of the splats, in their model space.
 *
 * @typedef {object} GSplatNhtView
 * @property {number[]} eye - The camera position.
 * @property {number[]} right - The camera right axis (image +x).
 * @property {number[]} down - The camera down axis (image +y).
 * @property {number[]} forward - The camera optical axis.
 * @property {number[]} optics - fx, fy, cx, cy in pixels, pixel centers at +0.5.
 * @property {number} width - Width in pixels.
 * @property {number} height - Height in pixels.
 * @property {number} [minRadius] - Coarse level: splats with a smaller projected radius in pixels
 * are culled. 0 (default) renders full detail.
 * @property {number} [targetWidth] - Width of the target the view is scaled down from, which the
 * renderer sizes its textures for. Defaults to the width.
 * @property {number} [targetHeight] - Height of the target. Defaults to the height.
 * @ignore
 */

// How long the camera must stay still before its view renders at full resolution, in
// milliseconds, so frames drawn between the camera updates of a motion keep the scaled view
const MOTION_SETTLE_MS = 100;

const _invModel = new Mat4();
const _camPos = new Vec3();
const _axis = new Vec3();

/**
 * @param {Float64Array} d - The view as numbers, see {@link GSplatNhtInstance#_computeViewData}.
 * @returns {GSplatNhtView} The view.
 */
const viewFromData = d => ({
    eye: [d[0], d[1], d[2]],
    right: [d[3], d[4], d[5]],
    down: [d[6], d[7], d[8]],
    forward: [d[9], d[10], d[11]],
    optics: [d[12], d[13], d[14], d[15]],
    width: d[16],
    height: d[17],
    minRadius: d[18]
});

/**
 * Renders a native NHT resource for the cameras that render a layer it is on. The renderer (WebGPU
 * compute, or the WebGL 2 fragment pipeline) produces the color and the optical depth of the view,
 * which a full screen composite writes into the camera's color and depth buffers, so the splats
 * depth test with the rest of the scene and depth readers (picking, depth effects) see them.
 *
 * The splats are rendered for one view at a time, the last camera that prepared the instance, and
 * the node's transform is expected to be rigid: the native metric depths are in model units.
 *
 * @ignore
 */
class GSplatNhtInstance {
    /** @type {GSplatNhtResource} */
    resource;

    /** @type {GraphNode} */
    node;

    /** @type {GSplatNhtRendererWebgpu|GSplatNhtRendererWebgl} */
    renderer;

    /** @type {MeshInstance} */
    meshInstance;

    /** @type {ShaderMaterial} */
    material;

    /**
     * Coarse level: splats with a projected radius below this number of pixels are culled. 0
     * renders full detail.
     *
     * @type {number}
     */
    minRadius = 0;

    /**
     * The resolution scale of the views rendered while the camera moves, in (0, 1]. Once the
     * camera has stopped for 100 milliseconds, the next frame renders the view at full resolution. 1 (default) always
     * renders at full resolution. Needs a renderer that supports scaled views (WebGPU); others
     * render at full resolution.
     *
     * @type {number}
     */
    motionScale = 1;

    /**
     * The full resolution view of the previous frame, as numbers, which tells whether the camera
     * moves.
     *
     * @type {Float64Array}
     */
    _prevViewData = new Float64Array(19);

    /**
     * Whether {@link _prevViewData} holds a view.
     *
     * @type {boolean}
     */
    _hasPrevView = false;

    /**
     * When the camera last moved, in milliseconds.
     *
     * @type {number}
     */
    _movedAt = -Infinity;

    /**
     * The scaled view of the current frame, as numbers.
     *
     * @type {Float64Array}
     */
    _scaledViewData = new Float64Array(19);

    /**
     * Target and rendered view sizes for the composite: target width, height, view width, height.
     *
     * @type {Float32Array}
     */
    _compositeSize = new Float32Array(4);

    /**
     * The view of the current frame, as numbers: eye, right, down, forward, optics, width, height,
     * coarse radius. Compared with the last rendered view to skip rendering an unchanged view.
     *
     * @type {Float64Array}
     */
    _viewData = new Float64Array(19);

    /**
     * The last rendered view, as numbers.
     *
     * @type {Float64Array}
     */
    _lastViewData = new Float64Array(19);

    /**
     * Whether {@link _lastViewData} holds a rendered view.
     *
     * @type {boolean}
     */
    hasView = false;

    /**
     * The last view rendered.
     *
     * @type {GSplatNhtView|null}
     */
    view = null;

    /**
     * Number of frames the renderer produced.
     *
     * @type {number}
     */
    renderCount = 0;

    /**
     * Called after a frame was rendered, with the instance.
     *
     * @type {Function|null}
     */
    onRendered = null;

    /**
     * @param {GSplatNhtResource} resource - The resource.
     * @param {GraphNode} node - The node providing the model transform.
     */
    constructor(resource, node) {
        this.resource = resource;
        this.node = node;
        const device = resource.device;
        this.renderer = device.supportsCompute ? new GSplatNhtRendererWebgpu(device, resource) : new GSplatNhtRendererWebgl(device, resource);

        this.material = new ShaderMaterial({
            uniqueName: 'GSplatNhtComposite',
            vertexGLSL: compositeVSGLSL,
            fragmentGLSL: compositePSGLSL,
            vertexWGSL: compositeVSWGSL,
            fragmentWGSL: compositePSWGSL,
            attributes: { vertex_position: SEMANTIC_POSITION }
        });
        this.material.cull = CULLFACE_NONE;
        this.material.blendType = BLEND_NONE;
        this.material.depthWrite = true;
        this.material.depthTest = true;
        this.material.depthFunc = FUNC_LESSEQUAL;
        this.material.update();

        // a triangle covering the viewport
        const mesh = new Mesh(device);
        mesh.setPositions(new Float32Array([-1, -1, 0, 3, -1, 0, -1, 3, 0]));
        mesh.update();
        this.meshInstance = new MeshInstance(mesh, this.material, node);
        this.meshInstance.cull = false;
        this.meshInstance.visible = false;
    }

    destroy() {
        this.renderer.destroy();
        this.meshInstance.destroy();
        this.material.destroy();
    }

    /**
     * Writes the model space pinhole view of a camera into an array of numbers: eye, right, down,
     * forward, optics (fx, fy, cx, cy in pixels), width, height, coarse radius.
     *
     * @param {Camera} camera - The camera.
     * @param {number} width - Target width in pixels.
     * @param {number} height - Target height in pixels.
     * @param {Float64Array} out - Receives the view, 19 numbers.
     * @returns {Float64Array} The view.
     * @private
     */
    _computeViewData(camera, width, height, out) {
        _invModel.copy(this.node.getWorldTransform()).invert();
        const cam = camera.node.getWorldTransform();
        cam.getTranslation(_camPos);
        _invModel.transformPoint(_camPos, _camPos);
        out[0] = _camPos.x;
        out[1] = _camPos.y;
        out[2] = _camPos.z;

        // right (+x), down (-y), forward (-z) axes of the camera, in model space
        const d = cam.data;
        for (let i = 0; i < 3; i++) {
            const sign = i === 0 ? 1 : -1;
            _axis.set(sign * d[i * 4], sign * d[i * 4 + 1], sign * d[i * 4 + 2]);
            _invModel.transformVector(_axis, _axis).normalize();
            out[3 + i * 3] = _axis.x;
            out[4 + i * 3] = _axis.y;
            out[5 + i * 3] = _axis.z;
        }

        // pixel intrinsics from the projection matrix, including an off-center principal point
        const p = camera.projectionMatrix.data;
        out[12] = p[0] * width / 2;
        out[13] = p[5] * height / 2;
        out[14] = width / 2 * (1 - p[8]);
        out[15] = height / 2 * (1 + p[9]);
        out[16] = width;
        out[17] = height;
        out[18] = this.minRadius;
        return out;
    }

    /**
     * Builds the model space pinhole view of a camera.
     *
     * @param {Camera} camera - The camera.
     * @param {number} width - Target width in pixels.
     * @param {number} height - Target height in pixels.
     * @returns {GSplatNhtView} The view.
     */
    computeView(camera, width, height) {
        return viewFromData(this._computeViewData(camera, width, height, new Float64Array(19)));
    }

    /**
     * Renders the splats for a camera, unless its view did not change since the last rendered
     * frame.
     *
     * @param {Camera} camera - The camera.
     * @param {number} width - Target width in pixels.
     * @param {number} height - Target height in pixels.
     * @returns {boolean} True if a new frame was rendered.
     */
    prepareView(camera, width, height) {
        const full = this._computeViewData(camera, width, height, this._viewData);
        const renderer = this.renderer;

        // while the camera moves, and shortly after, a scaled view
        const prev = this._prevViewData;
        let moving = false;
        for (let i = 0; i < 19 && this._hasPrevView && !moving; i++) {
            moving = full[i] !== prev[i];
        }
        prev.set(full);
        this._hasPrevView = true;
        const time = now();
        if (moving) this._movedAt = time;
        let data = full;
        const scale = this.motionScale;
        if (time - this._movedAt < MOTION_SETTLE_MS && scale > 0 && scale < 1 && renderer.supportsScaledView) {
            const scaledWidth = Math.max(1, Math.round(width * scale));
            const scaledHeight = Math.max(1, Math.round(height * scale));
            data = this._computeViewData(camera, scaledWidth, scaledHeight, this._scaledViewData);
        }

        const last = this._lastViewData;
        let changed = !this.hasView;
        for (let i = 0; i < 19 && !changed; i++) {
            changed = data[i] !== last[i];
        }
        let rendered = false;
        if (changed || renderer.needsRedraw) {
            const view = viewFromData(data);
            view.targetWidth = width;
            view.targetHeight = height;
            if (renderer.render(view) !== false) {
                last.set(data);
                this.hasView = true;
                this.view = view;
                this.renderCount++;
                rendered = true;
            }
        }
        if (renderer.colorTexture) {
            const size = this._compositeSize;
            size[0] = width;
            size[1] = height;
            size[2] = renderer.width;
            size[3] = renderer.height;
            this.material.setParameter('nhtColorMap', renderer.colorTexture);
            this.material.setParameter('nhtAuxMap', renderer.auxTexture);
            this.material.setParameter('nhtSize', size);
            this.meshInstance.visible = true;
        }
        if (rendered) this.onRendered?.(this);
        return rendered;
    }

    /**
     * Forces the next {@link prepareView} to render.
     */
    invalidate() {
        this.hasView = false;
    }

    /**
     * Reads back the last rendered frame: the sRGB color, and per pixel the native expected depth,
     * the coverage and the optical depth of the ray hits. Rows are top to bottom.
     *
     * @returns {Promise<{width: number, height: number, color: Uint8Array, aux: Float32Array}>} The frame.
     */
    async readback() {
        const { colorTexture, auxTexture, width, height } = this.renderer;
        const flip = this.renderer.flipY ?? false;
        const color = new Uint8Array(await colorTexture.read(0, 0, width, height, { immediate: true }));
        const auxRaw = await auxTexture.read(0, 0, width, height, { immediate: true });
        let aux = new Float32Array(auxRaw.buffer, auxRaw.byteOffset, width * height * 4);
        if (flip) {
            const c = new Uint8Array(color.length), a = new Float32Array(aux.length);
            for (let y = 0; y < height; y++) {
                c.set(color.subarray(y * width * 4, (y + 1) * width * 4), (height - 1 - y) * width * 4);
                a.set(aux.subarray(y * width * 4, (y + 1) * width * 4), (height - 1 - y) * width * 4);
            }
            return { width, height, color: c, aux: a };
        }
        aux = new Float32Array(aux);
        return { width, height, color, aux };
    }
}

export { GSplatNhtInstance };
