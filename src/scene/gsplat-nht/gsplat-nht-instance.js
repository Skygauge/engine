import { Mat4 } from '../../core/math/mat4.js';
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
 * @ignore
 */

const _invModel = new Mat4();
const _camPos = new Vec3();
const _axis = new Vec3();

/**
 * Renders a native NHT resource for the cameras that render a layer it is on. The renderer (WebGPU
 * compute, or the WebGL 2 fragment pipeline) produces the color and the optical depth of the view,
 * which a full screen composite writes into the camera's color and depth buffers, so the splats
 * depth test with the rest of the scene and depth readers (picking, depth effects) see them.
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
     * A key of the last rendered view, to skip rendering when the view did not change.
     *
     * @type {string}
     */
    _viewKey = '';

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
     * Builds the model space pinhole view of a camera.
     *
     * @param {Camera} camera - The camera.
     * @param {number} width - Target width in pixels.
     * @param {number} height - Target height in pixels.
     * @returns {GSplatNhtView} The view.
     */
    computeView(camera, width, height) {
        _invModel.copy(this.node.getWorldTransform()).invert();
        const cam = camera.node.getWorldTransform();
        cam.getTranslation(_camPos);
        _invModel.transformPoint(_camPos, _camPos);

        const axis = (index, sign) => {
            const d = cam.data;
            _axis.set(sign * d[index * 4], sign * d[index * 4 + 1], sign * d[index * 4 + 2]);
            _invModel.transformVector(_axis, _axis).normalize();
            return [_axis.x, _axis.y, _axis.z];
        };

        // pixel intrinsics from the projection matrix, including an off-center principal point
        const p = camera.projectionMatrix.data;
        return {
            eye: [_camPos.x, _camPos.y, _camPos.z],
            right: axis(0, 1),
            down: axis(1, -1),
            forward: axis(2, -1),
            optics: [p[0] * width / 2, p[5] * height / 2, width / 2 * (1 - p[8]), height / 2 * (1 + p[9])],
            width,
            height,
            minRadius: this.minRadius
        };
    }

    /**
     * Renders the splats for a camera, unless its view did not change since the last frame.
     *
     * @param {Camera} camera - The camera.
     * @param {number} width - Target width in pixels.
     * @param {number} height - Target height in pixels.
     * @param {GSplatNhtView} [view] - An explicit view to render instead of the camera's view.
     * @returns {boolean} True if a new frame was rendered.
     */
    prepareView(camera, width, height, view) {
        view ??= this.computeView(camera, width, height);
        const key = JSON.stringify(view);
        const renderer = this.renderer;
        let rendered = false;
        if (key !== this._viewKey || renderer.needsRedraw) {
            if (renderer.render(view) !== false) {
                this._viewKey = key;
                this.view = view;
                this.renderCount++;
                rendered = true;
            }
        }
        if (renderer.colorTexture) {
            this.material.setParameter('nhtColorMap', renderer.colorTexture);
            this.material.setParameter('nhtAuxMap', renderer.auxTexture);
            this.meshInstance.visible = true;
        }
        if (rendered) this.onRendered?.(this);
        return rendered;
    }

    /**
     * Forces the next {@link prepareView} to render.
     */
    invalidate() {
        this._viewKey = '';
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
