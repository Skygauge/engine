// WebGPU compute kernels of the native Neural Harmonic Textures (NHT) renderer.
//
// The per-splat projection, the ray evaluation of the anisotropic Gaussians, the harmonic feature
// accumulation and the decoder are ports of the native NHT CUDA renderer (Neural Harmonic Textures,
// https://github.com/nvlabs/neural-harmonic-textures, and gsplat, https://github.com/nerfstudio-project/gsplat,
// both Apache-2.0), following their arithmetic, evaluation order and FP16 rounding points so the
// output matches the native renderer. The projection, sorting, tile binning and tiled raster are
// performed on the GPU by the engine's compute pipeline.

import sortIndirectArgsCS from '../common/comp/sort-indirect-args.js';

// Shared camera uniforms. The camera is expressed in the model space of the splats.
const cameraUniforms = /* wgsl */`
uniform nhtEye: vec3f;
uniform nhtRight: vec3f;
uniform nhtDown: vec3f;
uniform nhtForward: vec3f;
// fx, fy, cx, cy in pixels
uniform nhtOptics: vec4f;
// width, height, tile columns, tile rows
uniform nhtImage: vec4u;
`;

/**
 * Projects each splat with the unscented transform used by the native renderer, culls it to the
 * frustum and the screen, and writes its sort key (the bits of its camera depth) and the rectangle
 * of 16x16 pixel tiles its support covers.
 */
export const computeGsplatNhtProjectSource = /* wgsl */`
#include "dispatchThreadsCS"
${cameraUniforms}
// near, far, coarse minimum radius in pixels (0 renders full detail), unused
uniform nhtCull: vec4f;

var<storage, read> geometry: array<vec4f>;
var<storage, read_write> sortKeys: array<u32>;
var<storage, read_write> tileRects: array<vec2u>;
var<storage, read_write> nhtStats: array<atomic<u32>>;

const UT_REST: f32 = 1.0 / 0.06;
const TILE: f32 = 16.0;

fn isFinite(v: f32) -> bool {
    return v == v && abs(v) < 3.0e38;
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3u) {
    if (!dispatchThreadInRange(gid)) { return; }
    let id = dispatchThreadIndex(gid);
    sortKeys[id] = 0xffffffffu;
    tileRects[id] = vec2u(0u);

    let fx = uniform.nhtOptics.x;
    let fy = uniform.nhtOptics.y;
    let cx = uniform.nhtOptics.z;
    let cy = uniform.nhtOptics.w;
    let width = f32(uniform.nhtImage.x);
    let height = f32(uniform.nhtImage.y);

    let g0 = geometry[id * 4u];
    let rel = g0.xyz - uniform.nhtEye;
    let u = dot(rel, uniform.nhtRight);
    let v = dot(rel, uniform.nhtDown);
    let w = dot(rel, uniform.nhtForward);
    if (w < uniform.nhtCull.x || w > uniform.nhtCull.y) { return; }

    var px: array<f32, 7>;
    var py: array<f32, 7>;
    var positive: array<bool, 7>;
    px[0] = fx * u / w + cx;
    py[0] = fy * v / w + cy;
    positive[0] = true;
    for (var axis = 0u; axis < 3u; axis++) {
        let g = geometry[id * 4u + axis + 1u];
        let s = g.xyz * g.w;
        let su = dot(s, uniform.nhtRight);
        let sv = dot(s, uniform.nhtDown);
        let sw = dot(s, uniform.nhtForward);
        let plus = w + sw;
        let minus = w - sw;
        positive[axis + 1u] = plus > 0.0;
        positive[axis + 4u] = minus > 0.0;
        px[axis + 1u] = select(0.0, fx * (u + su) / plus + cx, plus > 0.0);
        py[axis + 1u] = select(0.0, fy * (v + sv) / plus + cy, plus > 0.0);
        px[axis + 4u] = select(0.0, fx * (u - su) / minus + cx, minus > 0.0);
        py[axis + 4u] = select(0.0, fy * (v - sv) / minus + cy, minus > 0.0);
    }

    var mx = -99.0 * px[0];
    var my = -99.0 * py[0];
    var inside = false;
    for (var i = 0u; i < 7u; i++) {
        inside = inside || (positive[i] && px[i] >= -0.1 * width && px[i] < 1.1 * width &&
                            py[i] >= -0.1 * height && py[i] < 1.1 * height);
        if (i > 0u) {
            mx += UT_REST * px[i];
            my += UT_REST * py[i];
        }
    }
    if (!inside || !isFinite(mx + my)) { return; }

    var xx = 0.0;
    var xy = 0.0;
    var yy = 0.0;
    for (var i = 0u; i < 7u; i++) {
        let dx = px[i] - mx;
        let dy = py[i] - my;
        let weight = select(UT_REST, -96.01, i == 0u);
        xx += weight * dx * dx;
        xy += weight * dx * dy;
        yy += weight * dy * dy;
    }
    let detOrig = xx * yy - xy * xy;
    xx += 0.3;
    yy += 0.3;
    let det = xx * yy - xy * xy;
    if (det <= 0.0 || xx < 0.0 || yy < 0.0) { return; }
    let opacity = g0.w * sqrt(max(0.005 * 0.005, detOrig / det));
    if (opacity < 1.0 / 255.0) { return; }
    let extent = min(3.33, sqrt(2.0 * log(opacity * 255.0)));
    let traceHalf = (xx + yy) * 0.5;
    let eigen = traceHalf + sqrt(max(0.01, traceHalf * traceHalf - det));
    let rx = ceil(extent * sqrt(min(xx, eigen)));
    let ry = ceil(extent * sqrt(min(yy, eigen)));
    if ((rx <= 0.0 && ry <= 0.0) || mx + rx <= 0.0 || mx - rx >= width || my + ry <= 0.0 || my - ry >= height) { return; }
    if (max(rx, ry) < uniform.nhtCull.z) { return; }
    let tiles = vec2f(f32(uniform.nhtImage.z), f32(uniform.nhtImage.w));
    let x0 = u32(max(0.0, floor((mx - rx) / TILE)));
    let x1 = u32(min(tiles.x, ceil((mx + rx) / TILE)));
    let y0 = u32(max(0.0, floor((my - ry) / TILE)));
    let y1 = u32(min(tiles.y, ceil((my + ry) / TILE)));
    if (x0 >= x1 || y0 >= y1) { return; }

    sortKeys[id] = bitcast<u32>(w);
    tileRects[id] = vec2u(x0 | (x1 << 16u), y0 | (y1 << 16u));
    atomicAdd(&nhtStats[0], 1u);
}
`;

/**
 * For each splat in depth order, the number of tiles it covers. The prefix sum of the counts gives
 * the offset of its tile entries, so the entries are emitted in depth order.
 */
export const computeGsplatNhtCountSource = /* wgsl */`
#include "dispatchThreadsCS"
uniform nhtCount: u32;

var<storage, read> sortedIds: array<u32>;
var<storage, read> tileRects: array<vec2u>;
var<storage, read_write> tileCounts: array<u32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3u) {
    if (!dispatchThreadInRange(gid)) { return; }
    let rank = dispatchThreadIndex(gid);
    let rect = tileRects[sortedIds[rank]];
    let w = (rect.x >> 16u) - (rect.x & 0xffffu);
    let h = (rect.y >> 16u) - (rect.y & 0xffffu);
    tileCounts[rank] = w * h;
    if (rank == 0u) {
        tileCounts[uniform.nhtCount] = 0u;
    }
}
`;

/**
 * Emits a (tile, splat) entry for every tile a splat covers, in depth order of the splats.
 */
export const computeGsplatNhtEmitSource = /* wgsl */`
#include "dispatchThreadsCS"
uniform nhtImage: vec4u;
uniform nhtCapacity: u32;

var<storage, read> sortedIds: array<u32>;
var<storage, read> tileRects: array<vec2u>;
var<storage, read> tileCounts: array<u32>;
var<storage, read_write> pairKeys: array<u32>;
var<storage, read_write> pairIds: array<u32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3u) {
    if (!dispatchThreadInRange(gid)) { return; }
    let rank = dispatchThreadIndex(gid);
    let id = sortedIds[rank];
    let rect = tileRects[id];
    let x0 = rect.x & 0xffffu;
    let x1 = rect.x >> 16u;
    let y0 = rect.y & 0xffffu;
    let y1 = rect.y >> 16u;
    var offset = tileCounts[rank];
    for (var ty = y0; ty < y1; ty++) {
        for (var tx = x0; tx < x1; tx++) {
            if (offset < uniform.nhtCapacity) {
                pairKeys[offset] = ty * uniform.nhtImage.z + tx;
                pairIds[offset] = id;
            }
            offset++;
        }
    }
}
`;

/**
 * Reads the total number of tile entries, clamps it to the capacity, and writes the element count
 * and the indirect dispatch arguments of the tile sort and the tile range pass.
 */
export const computeGsplatNhtArgsSource = /* wgsl */`
${sortIndirectArgsCS}
uniform nhtCount: u32;
uniform nhtCapacity: u32;
uniform nhtSortSlot: u32;
uniform nhtRangeSlot: u32;
uniform nhtSortInfo: vec4u;

var<storage, read> tileCounts: array<u32>;
var<storage, read_write> pairCount: array<u32>;
var<storage, read_write> nhtStats: array<atomic<u32>>;
var<storage, read_write> indirectDispatchArgs: array<u32>;

@compute @workgroup_size(1)
fn main() {
    let total = tileCounts[uniform.nhtCount];
    let count = min(total, uniform.nhtCapacity);
    pairCount[0] = count;
    atomicStore(&nhtStats[1], total);
    writeSortIndirectArgs(uniform.nhtSortSlot, count, uniform.nhtSortInfo);
    let groups = (count + 255u) / 256u;
    let gx = min(groups, 65535u);
    let gy = select(1u, (groups + gx - 1u) / gx, gx > 0u);
    let off = uniform.nhtRangeSlot * 3u;
    indirectDispatchArgs[off] = gx;
    indirectDispatchArgs[off + 1u] = select(0u, gy, gx > 0u);
    indirectDispatchArgs[off + 2u] = 1u;
}
`;

/**
 * Clears the per-tile entry ranges.
 */
export const computeGsplatNhtClearSource = /* wgsl */`
#include "dispatchThreadsCS"
var<storage, read_write> tileRanges: array<vec2u>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3u) {
    if (!dispatchThreadInRange(gid)) { return; }
    tileRanges[dispatchThreadIndex(gid)] = vec2u(0u);
}
`;

/**
 * Finds the first and the end entry of each tile in the tile-sorted entries.
 */
export const computeGsplatNhtRangesSource = /* wgsl */`
var<storage, read> pairCount: array<u32>;
var<storage, read> sortedTiles: array<u32>;
var<storage, read_write> tileRanges: array<vec2u>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(num_workgroups) groups: vec3u, @builtin(local_invocation_index) lane: u32) {
    let i = (wg.y * groups.x + wg.x) * 256u + lane;
    let count = pairCount[0];
    if (i >= count) { return; }
    let tile = sortedTiles[i];
    if (i == 0u || sortedTiles[i - 1u] != tile) {
        tileRanges[tile].x = i;
    }
    if (i == count - 1u || sortedTiles[i + 1u] != tile) {
        tileRanges[tile].y = i + 1u;
    }
}
`;

/**
 * The tiled raster: a workgroup per 16x16 pixel tile walks the depth-ordered splats of the tile in
 * batches staged in workgroup memory. Each pixel evaluates the anisotropic Gaussians along its ray,
 * composites front to back with the native opacity limits and early termination, and accumulates
 * the harmonic latent features and the optical depth. Writes the decoder inputs of a band of rows.
 */
export const computeGsplatNhtRasterSource = /* wgsl */`
${cameraUniforms}
// first pixel row of the band, rows of the band, first tile row of the band, unused
uniform nhtBand: vec4u;

var<storage, read> geometry: array<vec4f>;
var<storage, read> phase: array<u32>;
var<storage, read> tileRanges: array<vec2u>;
var<storage, read> tileIds: array<u32>;
var<storage, read_write> features: array<u32>;
var nhtAux: texture_storage_2d<rgba32float, write>;

const BATCH: u32 = 128u;
var<workgroup> batchGeometry: array<vec4f, 512>;
var<workgroup> batchIds: array<u32, 128>;
var<workgroup> doneCount: atomic<u32>;
var<workgroup> doneTotal: u32;

@compute @workgroup_size(16, 16)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_id) lid: vec3u, @builtin(local_invocation_index) lane: u32) {
    let tileY = wg.y + uniform.nhtBand.z;
    let px = wg.x * 16u + lid.x;
    let py = tileY * 16u + lid.y;
    let inside = px < uniform.nhtImage.x && py < uniform.nhtImage.y && py < uniform.nhtBand.x + uniform.nhtBand.y;
    let range = tileRanges[tileY * uniform.nhtImage.z + wg.x];

    let uv = (vec2f(f32(px), f32(py)) + 0.5 - uniform.nhtOptics.zw) / uniform.nhtOptics.xy;
    let ray = normalize(uniform.nhtForward + uv.x * uniform.nhtRight + uv.y * uniform.nhtDown);
    let opticalRayScale = dot(ray, uniform.nhtForward);
    var latent: array<vec2f, 12>;
    var transmission = 1.0;
    var depthSum = 0.0;
    var depthWeight = 0.0;
    var expectedSum = 0.0;
    var done = !inside;

    for (var base = range.x; base < range.y; base += BATCH) {
        let entry = base + lane;
        if (lane < BATCH && entry < range.y) {
            let id = tileIds[entry];
            batchIds[lane] = id;
            batchGeometry[lane * 4u] = geometry[id * 4u];
            batchGeometry[lane * 4u + 1u] = geometry[id * 4u + 1u];
            batchGeometry[lane * 4u + 2u] = geometry[id * 4u + 2u];
            batchGeometry[lane * 4u + 3u] = geometry[id * 4u + 3u];
        }
        if (lane == 0u) {
            atomicStore(&doneCount, 0u);
        }
        workgroupBarrier();

        let batch = min(BATCH, range.y - base);
        if (!done) {
            for (var k = 0u; k < batch; k++) {
                let meanOpacity = batchGeometry[k * 4u];
                let localX = batchGeometry[k * 4u + 1u].xyz;
                let localY = batchGeometry[k * 4u + 2u].xyz;
                let localZ = batchGeometry[k * 4u + 3u].xyz;
                let relative = uniform.nhtEye - meanOpacity.xyz;
                let origin = vec3f(dot(relative, localX), dot(relative, localY), dot(relative, localZ));
                let localRay = vec3f(dot(ray, localX), dot(ray, localY), dot(ray, localZ));
                let direction = normalize(localRay);
                let along = dot(origin, direction);
                let p = origin - along * direction;
                let alpha = min(0.99, meanOpacity.w * exp(-0.5 * dot(p, p)));
                if (alpha < 1.0 / 255.0) { continue; }
                let remainder = transmission * (1.0 - alpha);
                if (remainder <= 0.0001) {
                    done = true;
                    break;
                }
                let weight = alpha * transmission;
                transmission = remainder;
                let hitDepth = -along * opticalRayScale / length(localRay);
                if (hitDepth > 0.0) {
                    depthSum += weight * hitDepth;
                    depthWeight += weight;
                }
                // the native expected depth (gsplat ED): the camera depth of the mean
                expectedSum += weight * dot(meanOpacity.xyz - uniform.nhtEye, uniform.nhtForward);

                let x = 0.816496580927726 * p.x;
                let y0 = -0.471404520791032 * p.y;
                let z = -p.z / 3.0;
                let bary = 0.25 * vec4f(1.0 + x + y0 + z, 1.0 - x + y0 + z, 1.0 + 0.942809041582063 * p.y + z, 1.0 + p.z);
                let first = batchIds[k] * 24u;
                for (var j = 0u; j < 6u; j++) {
                    let angle = bary.x * unpack2x16float(phase[first + j])
                        + bary.y * unpack2x16float(phase[first + j + 6u])
                        + bary.z * unpack2x16float(phase[first + j + 12u])
                        + bary.w * unpack2x16float(phase[first + j + 18u]);
                    latent[j * 2u] += weight * vec2f(sin(angle.x), cos(angle.x));
                    latent[j * 2u + 1u] += weight * vec2f(sin(angle.y), cos(angle.y));
                }
            }
        }

        if (done) {
            atomicAdd(&doneCount, 1u);
        }
        workgroupBarrier();
        if (lane == 0u) {
            doneTotal = atomicLoad(&doneCount);
        }
        if (workgroupUniformLoad(&doneTotal) == 256u) {
            break;
        }
    }

    if (!inside) { return; }
    let dest = ((py - uniform.nhtBand.x) * uniform.nhtImage.x + px) * 24u;
    for (var j = 0u; j < 12u; j++) { features[dest + j] = pack2x16float(latent[j]); }
    let d = ray * 3.0;
    features[dest + 12u] = pack2x16float(vec2f(0.282094791773878, -0.488602511902920 * d.y));
    features[dest + 13u] = pack2x16float(vec2f(0.488602511902920 * d.z, -0.488602511902920 * d.x));
    features[dest + 14u] = pack2x16float(vec2f(1.092548430592079 * d.x * d.y, -1.092548430592079 * d.y * d.z));
    features[dest + 15u] = pack2x16float(vec2f(0.946174695757560 * d.z * d.z - 0.315391565252520, -1.092548430592079 * d.x * d.z));
    features[dest + 16u] = pack2x16float(vec2f(0.546274215296040 * (d.x * d.x - d.y * d.y), 1.0));
    for (var j = 17u; j < 24u; j++) { features[dest + j] = pack2x16float(vec2f(1.0)); }
    // r: native expected depth, g: coverage, b: optical depth of the ray hits
    let coverage = 1.0 - transmission;
    let hitDepth = select(0.0, depthSum / max(depthWeight, 1.0e-8), depthWeight >= 1.0 / 255.0);
    let expectedDepth = select(0.0, expectedSum / max(coverage, 1.0e-10), coverage > 0.0);
    textureStore(nhtAux, vec2u(px, py), vec4f(expectedDepth, coverage, hitDepth, 0.0));
}
`;

/**
 * A fully connected decoder layer over the latent features of a band of pixels, with FP16 inputs
 * and weights, an FP32 accumulator rounded to FP16 after each tile of 16 inputs (as the native
 * tensor core inference does), and ReLU, or a sigmoid on the final layer.
 *
 * A workgroup computes a tile of 64 pixels by all the output neurons of the layer. Each tile of 16
 * inputs of the activations and the weights is staged in workgroup memory, and each thread
 * accumulates 4 pixels by 8 neurons in registers. Every accumulator adds its inputs in their order
 * with fused multiply-adds, so the result matches the native accumulation.
 */
export const computeGsplatNhtDenseSource = /* wgsl */`
// width, rows of the band, unused, unused
uniform nhtDense: vec4u;

var<storage, read> source: array<u32>;
var<storage, read> weights: array<u32>;
var<storage, read_write> dest: array<u32>;

const IN_WORDS: u32 = {IN_WORDS}u;
const OUT_WORDS: u32 = {OUT_WORDS}u;
const WEIGHT_OFFSET: u32 = {WEIGHT_OFFSET}u;
const FINAL_LAYER: u32 = {FINAL_LAYER}u;
const OUTPUTS: u32 = OUT_WORDS * 2u;
const GROUPS: u32 = OUTPUTS / 8u;
const THREADS: u32 = 16u * GROUPS;

// per input of the tile: the activations of the 64 pixels (as 16 vec4), the weights of the neurons
var<workgroup> activations: array<vec4f, 256>;
var<workgroup> weightTile: array<vec4f, 16u * OUTPUTS / 4u>;

fn round16(v: vec4f) -> vec4f {
    return vec4f(unpack2x16float(pack2x16float(v.xy)), unpack2x16float(pack2x16float(v.zw)));
}

@compute @workgroup_size(THREADS)
fn main(@builtin(workgroup_id) block: vec3u, @builtin(local_invocation_index) lane: u32) {
    let pixelCount = uniform.nhtDense.x * uniform.nhtDense.y;
    let firstPixel = (block.y * 65535u + block.x) * 64u;
    let pg = lane % 16u;
    let ng = lane / 16u;

    // accumulators: neuron n of the thread's 8, for its 4 pixels
    var acc: array<vec4f, 8>;

    for (var k = 0u; k < IN_WORDS; k += 8u) {
        // stage the activations: 64 pixels x 8 words
        for (var e = lane; e < 512u; e += THREADS) {
            let px = e / 8u;
            let word = e % 8u;
            let pixel = firstPixel + px;
            var a = vec2f(0.0);
            if (pixel < pixelCount) {
                a = unpack2x16float(source[pixel * IN_WORDS + k + word]);
            }
            // input i = 2 * word (+1), pixel px: vec4 index i * 16 + px / 4, component px % 4
            let slot = px / 4u;
            let comp = px % 4u;
            activations[(2u * word) * 16u + slot][comp] = a.x;
            activations[(2u * word + 1u) * 16u + slot][comp] = a.y;
        }
        // stage the weights: OUTPUTS neurons x 8 words
        for (var e = lane; e < OUTPUTS * 8u; e += THREADS) {
            let neuron = e / 8u;
            let word = e % 8u;
            let w = unpack2x16float(weights[WEIGHT_OFFSET + neuron * IN_WORDS + k + word]);
            let slot = neuron / 4u;
            let comp = neuron % 4u;
            weightTile[(2u * word) * (OUTPUTS / 4u) + slot][comp] = w.x;
            weightTile[(2u * word + 1u) * (OUTPUTS / 4u) + slot][comp] = w.y;
        }
        workgroupBarrier();

        for (var i = 0u; i < 16u; i++) {
            let a = activations[i * 16u + pg];
            let w0 = weightTile[i * (OUTPUTS / 4u) + ng * 2u];
            let w1 = weightTile[i * (OUTPUTS / 4u) + ng * 2u + 1u];
            acc[0] = fma(a, vec4f(w0.x), acc[0]);
            acc[1] = fma(a, vec4f(w0.y), acc[1]);
            acc[2] = fma(a, vec4f(w0.z), acc[2]);
            acc[3] = fma(a, vec4f(w0.w), acc[3]);
            acc[4] = fma(a, vec4f(w1.x), acc[4]);
            acc[5] = fma(a, vec4f(w1.y), acc[5]);
            acc[6] = fma(a, vec4f(w1.z), acc[6]);
            acc[7] = fma(a, vec4f(w1.w), acc[7]);
        }
        // the native inference rounds its FP16 accumulator after each tile of 16 inputs
        for (var n = 0u; n < 8u; n++) {
            acc[n] = round16(acc[n]);
        }
        workgroupBarrier();
    }

    for (var n = 0u; n < 8u; n++) {
        if (FINAL_LAYER != 0u) {
            let exp16 = round16(exp(-acc[n]));
            acc[n] = vec4f(1.0) / round16(vec4f(1.0) + exp16);
        } else {
            acc[n] = max(acc[n], vec4f(0.0));
        }
    }
    for (var p = 0u; p < 4u; p++) {
        let pixel = firstPixel + pg * 4u + p;
        if (pixel < pixelCount) {
            let base = pixel * OUT_WORDS + ng * 4u;
            dest[base] = pack2x16float(vec2f(acc[0][p], acc[1][p]));
            dest[base + 1u] = pack2x16float(vec2f(acc[2][p], acc[3][p]));
            dest[base + 2u] = pack2x16float(vec2f(acc[4][p], acc[5][p]));
            dest[base + 3u] = pack2x16float(vec2f(acc[6][p], acc[7][p]));
        }
    }
}
`;

/**
 * Encodes the decoded linear color of a band of pixels to sRGB.
 */
export const computeGsplatNhtColorSource = /* wgsl */`
// width, rows of the band, first pixel row of the band, unused
uniform nhtDense: vec4u;

var<storage, read> decoded: array<u32>;
var nhtColor: texture_storage_2d<rgba8unorm, write>;

fn srgb(value: vec3f) -> vec3f {
    let c = clamp(value, vec3f(0.0), vec3f(1.0));
    return select(1.055 * pow(c, vec3f(1.0 / 2.4)) - 0.055, 12.92 * c, c <= vec3f(0.0031308));
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) thread: vec3u) {
    if (thread.x >= uniform.nhtDense.x || thread.y >= uniform.nhtDense.y) { return; }
    let index = (thread.y * uniform.nhtDense.x + thread.x) * 8u;
    let rgb = vec3f(unpack2x16float(decoded[index]), unpack2x16float(decoded[index + 1u]).x);
    textureStore(nhtColor, vec2u(thread.x, thread.y + uniform.nhtDense.z), vec4f(srgb(rgb), 1.0));
}
`;
