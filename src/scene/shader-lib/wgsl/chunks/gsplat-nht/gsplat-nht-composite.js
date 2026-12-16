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

@fragment
fn fragmentMain(input: FragmentInput) -> FragmentOutput {
    var output: FragmentOutput;
    let size = vec2i(textureDimensions(nhtColorMap, 0));
    var p = vec2i(floor(pcPosition.xy));
    if (uniform.projectionFlipY < 0.0) {
        p.y = size.y - 1 - p.y;
    }
    p = clamp(p, vec2i(0), size - 1);

    // the view stores sRGB encoded color, the camera's display encoding
    output.color = vec4f(textureLoad(nhtColorMap, p, 0).rgb, 1.0);

    // the optical depth is the distance along the optical axis; uncovered pixels go to the far plane
    let depth = textureLoad(nhtAuxMap, p, 0).r;
    let clip = uniform.matrix_projection * vec4f(0.0, 0.0, -select(1.0e20, depth, depth > 0.0), 1.0);
    output.fragDepth = clamp(clip.z / clip.w, 0.0, 1.0);
    return output;
}
`;
