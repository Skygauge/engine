// Writes the color and the native optical depth of a rendered NHT view into the camera's color and
// depth buffers, using a triangle covering the viewport.

export const gsplatNhtCompositeVS = /* glsl */`
attribute vec3 vertex_position;

void main(void) {
    gl_Position = vec4(vertex_position.xy, 0.0, 1.0);
}
`;

export const gsplatNhtCompositePS = /* glsl */`
uniform highp sampler2D nhtColorMap;
uniform highp sampler2D nhtAuxMap;
uniform mat4 matrix_projection;
uniform float projectionFlipY;

void main(void) {
    ivec2 size = textureSize(nhtColorMap, 0);
    ivec2 p = ivec2(floor(gl_FragCoord.xy));
    // the view stores its rows top to bottom, the framebuffer bottom to top
    if (projectionFlipY > 0.0) {
        p.y = size.y - 1 - p.y;
    }
    p = clamp(p, ivec2(0), size - 1);

    // the view stores sRGB encoded color, the camera's display encoding
    gl_FragColor = vec4(texelFetch(nhtColorMap, p, 0).rgb, 1.0);

    // the optical depth is the distance along the optical axis; uncovered pixels go to the far plane
    float depth = texelFetch(nhtAuxMap, p, 0).r;
    vec4 clip = matrix_projection * vec4(0.0, 0.0, -(depth > 0.0 ? depth : 1.0e20), 1.0);
    gl_FragDepth = clamp(clip.z / clip.w * 0.5 + 0.5, 0.0, 1.0);
}
`;
