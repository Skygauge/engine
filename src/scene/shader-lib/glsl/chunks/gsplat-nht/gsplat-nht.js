// WebGL 2 fragment pipeline of the native Neural Harmonic Textures (NHT) renderer.
//
// The ray evaluation of the anisotropic Gaussians, the harmonic feature accumulation and the decoder
// are ports of the native NHT CUDA renderer (Neural Harmonic Textures and gsplat, Apache-2.0),
// following its arithmetic, evaluation order and FP16 rounding points. A band of rows is rendered at
// a time: a features pass walks the depth-ordered splats of each pixel's 16x16 tile, and the decoder
// layers run as fragment passes over the latent features.

export const gsplatNhtQuadVS = /* glsl */`
attribute vec2 vertex_position;
void main(void) {
    gl_Position = vec4(vertex_position, 0.5, 1.0);
}
`;

const camera = /* glsl */`
uniform vec3 nhtEye;
uniform vec3 nhtRight;
uniform vec3 nhtDown;
uniform vec3 nhtForward;
uniform vec4 nhtOptics;
// width, rows of the band, tile columns, first row of the band
uniform ivec4 nhtBand;

vec3 sceneRay(ivec2 p) {
    vec2 uv = (vec2(p + ivec2(0, nhtBand.w)) + 0.5 - nhtOptics.zw) / nhtOptics.xy;
    return normalize(nhtForward + nhtRight * uv.x + nhtDown * uv.y);
}
`;

export const gsplatNhtFeaturesPS = /* glsl */`
${camera}
uniform highp sampler2D nhtGeometry;
uniform highp usampler2D nhtPhase;
uniform highp usampler2D nhtTiles;

ivec2 dataAddress(uint index) {
    return ivec2(int(index & 2047u), int(index >> 11u));
}

uint tileValue(uint index) {
    return texelFetch(nhtTiles, dataAddress(index), 0).x;
}

void main(void) {
    ivec2 pixel = ivec2(gl_FragCoord.xy);
    vec3 ray = sceneRay(pixel);
    uint tile = uint((pixel.y + nhtBand.w) / 16) * uint(nhtBand.z) + uint(pixel.x / 16);
    vec2 latent[12];
    for (int j = 0; j < 12; j++) latent[j] = vec2(0.0);
    float transmission = 1.0;
    float depthSum = 0.0, depthWeight = 0.0, expectedSum = 0.0;
    float opticalRayScale = dot(ray, nhtForward);
    uint end = tileValue(tile + 1u);
    for (uint hit = tileValue(tile); hit < end; hit++) {
        uint id = tileValue(hit);
        uint g = id * 4u;
        vec4 meanOpacity = texelFetch(nhtGeometry, dataAddress(g), 0);
        vec3 localX = texelFetch(nhtGeometry, dataAddress(g + 1u), 0).xyz;
        vec3 localY = texelFetch(nhtGeometry, dataAddress(g + 2u), 0).xyz;
        vec3 localZ = texelFetch(nhtGeometry, dataAddress(g + 3u), 0).xyz;
        vec3 relative = nhtEye - meanOpacity.xyz;
        vec3 origin = vec3(dot(relative, localX), dot(relative, localY), dot(relative, localZ));
        vec3 localRay = vec3(dot(ray, localX), dot(ray, localY), dot(ray, localZ));
        vec3 direction = normalize(localRay);
        float along = dot(origin, direction);
        vec3 p = origin - along * direction;
        float alpha = min(0.99, meanOpacity.w * exp(-0.5 * dot(p, p)));
        if (alpha < 1.0 / 255.0) continue;
        float remainder = transmission * (1.0 - alpha);
        if (remainder <= 0.0001) break;
        float weight = alpha * transmission;
        transmission = remainder;
        float hitDepth = -along * opticalRayScale / length(localRay);
        if (hitDepth > 0.0) {
            depthSum += weight * hitDepth;
            depthWeight += weight;
        }
        // the native expected depth (gsplat ED): the camera depth of the mean
        expectedSum += weight * dot(meanOpacity.xyz - nhtEye, nhtForward);
        float x = 0.816496580927726 * p.x;
        float y = -0.471404520791032 * p.y;
        float z = -p.z / 3.0;
        vec4 bary = 0.25 * vec4(1.0 + x + y + z, 1.0 - x + y + z, 1.0 + 0.942809041582063 * p.y + z, 1.0 + p.z);
        uvec4 phases[6];
        for (int j = 0; j < 6; j++) phases[j] = texelFetch(nhtPhase, dataAddress(id * 6u + uint(j)), 0);
        for (int j = 0; j < 6; j++) {
            vec2 angle = bary.x * unpackHalf2x16(phases[j / 4][j % 4])
                + bary.y * unpackHalf2x16(phases[(j + 6) / 4][(j + 6) % 4])
                + bary.z * unpackHalf2x16(phases[(j + 12) / 4][(j + 12) % 4])
                + bary.w * unpackHalf2x16(phases[(j + 18) / 4][(j + 18) % 4]);
            latent[j * 2] += weight * vec2(sin(angle.x), cos(angle.x));
            latent[j * 2 + 1] += weight * vec2(sin(angle.y), cos(angle.y));
        }
    }
    pcFragColor0 = uvec4(packHalf2x16(latent[0]), packHalf2x16(latent[1]), packHalf2x16(latent[2]), packHalf2x16(latent[3]));
    pcFragColor1 = uvec4(packHalf2x16(latent[4]), packHalf2x16(latent[5]), packHalf2x16(latent[6]), packHalf2x16(latent[7]));
    pcFragColor2 = uvec4(packHalf2x16(latent[8]), packHalf2x16(latent[9]), packHalf2x16(latent[10]), packHalf2x16(latent[11]));
    // r: native expected depth, g: coverage, b: optical depth of the ray hits
    float coverage = 1.0 - transmission;
    float hitDepth = depthWeight >= 1.0 / 255.0 ? depthSum / depthWeight : 0.0;
    float expectedDepth = coverage > 0.0 ? expectedSum / max(coverage, 1.0e-10) : 0.0;
    pcFragColor3 = vec4(expectedDepth, coverage, hitDepth, 0.0);
}
`;

export const gsplatNhtDensePS = /* glsl */`
${camera}
uniform highp usampler2D nhtWeights;
#ifdef FIRST_LAYER
uniform highp usampler2D nhtFeatures0;
uniform highp usampler2D nhtFeatures1;
uniform highp usampler2D nhtFeatures2;
#else
uniform highp usampler2D nhtActivations;
#endif
#ifdef FINAL_LAYER
uniform highp sampler2D nhtAuxBand;
#endif

vec4 halfRounded(vec4 v) {
    return vec4(unpackHalf2x16(packHalf2x16(v.xy)), unpackHalf2x16(packHalf2x16(v.zw)));
}

#ifdef FIRST_LAYER
uvec4 inputGroup(int group, ivec2 pixel, vec3 d) {
    if (group == 0) return texelFetch(nhtFeatures0, pixel, 0);
    if (group == 1) return texelFetch(nhtFeatures1, pixel, 0);
    if (group == 2) return texelFetch(nhtFeatures2, pixel, 0);
    if (group == 3) return uvec4(
        packHalf2x16(vec2(0.282094791773878, -0.488602511902920 * d.y)),
        packHalf2x16(vec2(0.488602511902920 * d.z, -0.488602511902920 * d.x)),
        packHalf2x16(vec2(1.092548430592079 * d.x * d.y, -1.092548430592079 * d.y * d.z)),
        packHalf2x16(vec2(0.946174695757560 * d.z * d.z - 0.315391565252520, -1.092548430592079 * d.x * d.z))
    );
    uint ones = packHalf2x16(vec2(1.0));
    if (group == 4) return uvec4(packHalf2x16(vec2(0.546274215296040 * (d.x * d.x - d.y * d.y), 1.0)), ones, ones, ones);
    return uvec4(ones);
}
#endif

void main(void) {
    ivec2 location = ivec2(gl_FragCoord.xy);
    #ifdef FINAL_LAYER
    // the final layer writes the band into the full size outputs
    location.y -= nhtBand.w;
    #endif
    int group = location.y / nhtBand.y;
    ivec2 pixel = ivec2(location.x, location.y % nhtBand.y);
    vec4 h0 = vec4(0.0), h1 = vec4(0.0);
    #ifdef FIRST_LAYER
    vec3 d = 3.0 * sceneRay(pixel);
    #endif

    for (int k = 0; k < INPUT_GROUPS; k++) {
        #ifdef FIRST_LAYER
        uvec4 values = inputGroup(k, pixel, d);
        #else
        uvec4 values = texelFetch(nhtActivations, pixel + ivec2(0, k * nhtBand.y), 0);
        #endif
        for (int j = 0; j < 4; j++) {
            vec2 v = unpackHalf2x16(values[j]);
            int column = k * 8 + j * 2;
            uvec4 w0 = texelFetch(nhtWeights, ivec2(column, WEIGHT_ROW + group), 0);
            uvec4 w1 = texelFetch(nhtWeights, ivec2(column + 1, WEIGHT_ROW + group), 0);
            h0 += v.x * vec4(unpackHalf2x16(w0.x), unpackHalf2x16(w0.y));
            h0 += v.y * vec4(unpackHalf2x16(w1.x), unpackHalf2x16(w1.y));
            #ifndef FINAL_LAYER
            h1 += v.x * vec4(unpackHalf2x16(w0.z), unpackHalf2x16(w0.w));
            h1 += v.y * vec4(unpackHalf2x16(w1.z), unpackHalf2x16(w1.w));
            #endif
        }
        if (k % 2 == 1) {
            h0 = halfRounded(h0);
            h1 = halfRounded(h1);
        }
    }

    #ifdef FINAL_LAYER
    vec4 exp16 = halfRounded(exp(-h0));
    vec3 linearRGB = halfRounded(vec4(1.0) / halfRounded(vec4(1.0) + exp16)).rgb;
    vec3 encoded = mix(1.055 * pow(linearRGB, vec3(1.0 / 2.4)) - 0.055, 12.92 * linearRGB,
        lessThanEqual(linearRGB, vec3(0.0031308)));
    pcFragColor0 = vec4(encoded, 1.0);
    pcFragColor1 = texelFetch(nhtAuxBand, pixel, 0);
    #else
    h0 = max(h0, vec4(0.0));
    h1 = max(h1, vec4(0.0));
    pcFragColor0 = uvec4(packHalf2x16(h0.xy), packHalf2x16(h0.zw), packHalf2x16(h1.xy), packHalf2x16(h1.zw));
    #endif
}
`;
