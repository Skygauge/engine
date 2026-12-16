// Writes the color and the native optical depth of a rendered NHT view into the camera's color and
// depth buffers, using a triangle covering the viewport.

export const gsplatNhtCompositeVS = /* wgsl */`
attribute vertex_position: vec3f;

@vertex
fn vertexMain(input: VertexInput) -> VertexOutput {
    var output: VertexOutput;
    output.position = vec4f(input.vertex_position.xy, 0.0, 1.0);
    return output;
}
`;

export const gsplatNhtCompositePS = /* wgsl */`
var nhtColorMap: texture_2d<f32>;
var nhtAuxMap: texture_2d<uff>;
uniform matrix_projection: mat4x4f;
uniform projectionFlipY: f32;
// the target size and the size of the rendered view, smaller while the camera moves
uniform nhtSize: vec4f;

@fragment
fn fragmentMain(input: FragmentInput) -> FragmentOutput {
    var output: FragmentOutput;
    let targetSize = vec2i(uniform.nhtSize.xy);
    let size = vec2i(uniform.nhtSize.zw);
    var p = vec2i(floor(pcPosition.xy));
    if (uniform.projectionFlipY < 0.0) {
        p.y = targetSize.y - 1 - p.y;
    }

    // the view stores sRGB encoded color, the camera's display encoding
    var color: vec3f;
    var depth: f32;
    if (all(size == targetSize)) {
        p = clamp(p, vec2i(0), size - 1);
        color = textureLoad(nhtColorMap, p, 0).rgb;
        depth = textureLoad(nhtAuxMap, p, 0).r;
    } else {
        // a scaled view: bilinear color, the nearest depth
        let uv = (vec2f(p) + 0.5) * uniform.nhtSize.zw / uniform.nhtSize.xy - 0.5;
        let p0 = vec2i(floor(uv));
        let f = uv - floor(uv);
        let p00 = clamp(p0, vec2i(0), size - 1);
        let p11 = clamp(p0 + 1, vec2i(0), size - 1);
        let top = mix(textureLoad(nhtColorMap, p00, 0).rgb, textureLoad(nhtColorMap, vec2i(p11.x, p00.y), 0).rgb, f.x);
        let bottom = mix(textureLoad(nhtColorMap, vec2i(p00.x, p11.y), 0).rgb, textureLoad(nhtColorMap, p11, 0).rgb, f.x);
        color = mix(top, bottom, f.y);
        depth = textureLoad(nhtAuxMap, clamp(vec2i(round(uv)), vec2i(0), size - 1), 0).r;
    }
    output.color = vec4f(color, 1.0);

    // the optical depth is the distance along the optical axis; uncovered pixels go to the far plane
    let clip = uniform.matrix_projection * vec4f(0.0, 0.0, -select(1.0e20, depth, depth > 0.0), 1.0);
    output.fragDepth = clamp(clip.z / clip.w, 0.0, 1.0);
    return output;
}
`;
