// WebGPU compute kernels of the native Neural Harmonic Textures (NHT) renderer.
//
// The per-splat projection, the ray evaluation of the anisotropic Gaussians, the harmonic feature
// accumulation and the decoder are ports of the native NHT CUDA renderer (Neural Harmonic Textures,
// https://github.com/nvlabs/neural-harmonic-textures, and gsplat, https://github.com/nerfstudio-project/gsplat,
// both Apache-2.0), following their arithmetic, evaluation order and FP16 rounding points so the
// output matches the native renderer. The projection, sorting, tile binning and tiled raster are
// performed on the GPU by the engine's compute pipeline.

import sortIndirectArgsCS from '../common/comp/sort-indirect-args.js';

// Rounds FP32 values to the nearest FP16 value (ties to even, subnormals kept, overflow to infinity),
// as the native renderer rounds, using FP32 arithmetic. The rounding of the WGSL pack2x16float
// builtin is implementation defined, and drivers differ (NVIDIA 580 and 595 gave different decoder
// output with it). Packing a value rounded here is exact on any implementation.
//
// Rounds the FP32 mantissa to the 10 bits of FP16, to nearest even, with integer operations: exact
// over the normal FP16 range. Below it (magnitudes under 2^-14) the result keeps 10 mantissa bits
// instead of the fixed 2^-24 step of FP16 subnormals, within 2^-25, and beyond 65504 it stays finite
// instead of overflowing to infinity.
// The words of the decoder inputs stored per pixel: 12 of the latent features and 5 of the view
// direction encoding (the last ending with the first constant input of 1). The remaining 14 inputs,
// all 1, are not stored.
const nhtFeatureWords = /* wgsl */`
const FEATURE_WORDS: u32 = 17u;
`;

const nhtHalfSource = /* wgsl */`
fn nhtRound16v4(v: vec4f) -> vec4f {
    let b = bitcast<vec4u>(v);
    return bitcast<vec4f>((b + vec4u(0xfffu) + ((b >> vec4u(13u)) & vec4u(1u))) & vec4u(0xffffe000u));
}
`;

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
${nhtFeatureWords}
// first pixel row of the band, rows of the band, first tile row of the band, unused
uniform nhtBand: vec4u;

var<storage, read> geometry: array<vec4f>;
var<storage, read> phase: array<u32>;
var<storage, read> tileRanges: array<vec2u>;
var<storage, read> tileIds: array<u32>;
var<storage, read_write> features: array<u32>;
var nhtAux: texture_storage_2d<rgba32float, write>;

const BATCH: u32 = 64u;
var<workgroup> batchGeometry: array<vec4f, BATCH * 4u>;
var<workgroup> batchPhase: array<u32, BATCH * 24u>;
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
            batchGeometry[lane * 4u] = geometry[id * 4u];
            batchGeometry[lane * 4u + 1u] = geometry[id * 4u + 1u];
            batchGeometry[lane * 4u + 2u] = geometry[id * 4u + 2u];
            batchGeometry[lane * 4u + 3u] = geometry[id * 4u + 3u];
        }
        // the harmonic phases of the batch, read by every pixel of the tile
        for (var e = lane; e < BATCH * 24u; e += 256u) {
            let slot = e / 24u;
            if (base + slot < range.y) {
                batchPhase[e] = phase[tileIds[base + slot] * 24u + e % 24u];
            }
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
                let first = k * 24u;
                for (var j = 0u; j < 6u; j++) {
                    let angle = bary.x * unpack2x16float(batchPhase[first + j])
                        + bary.y * unpack2x16float(batchPhase[first + j + 6u])
                        + bary.z * unpack2x16float(batchPhase[first + j + 12u])
                        + bary.w * unpack2x16float(batchPhase[first + j + 18u]);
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
    let dest = ((py - uniform.nhtBand.x) * uniform.nhtImage.x + px) * FEATURE_WORDS;
    for (var j = 0u; j < 12u; j++) { features[dest + j] = pack2x16float(latent[j]); }
    let d = ray * 3.0;
    features[dest + 12u] = pack2x16float(vec2f(0.282094791773878, -0.488602511902920 * d.y));
    features[dest + 13u] = pack2x16float(vec2f(0.488602511902920 * d.z, -0.488602511902920 * d.x));
    features[dest + 14u] = pack2x16float(vec2f(1.092548430592079 * d.x * d.y, -1.092548430592079 * d.y * d.z));
    features[dest + 15u] = pack2x16float(vec2f(0.946174695757560 * d.z * d.z - 0.315391565252520, -1.092548430592079 * d.x * d.z));
    features[dest + 16u] = pack2x16float(vec2f(0.546274215296040 * (d.x * d.x - d.y * d.y), 1.0));
    // r: native expected depth, g: coverage, b: optical depth of the ray hits
    let coverage = 1.0 - transmission;
    let hitDepth = select(0.0, depthSum / max(depthWeight, 1.0e-8), depthWeight >= 1.0 / 255.0);
    let expectedDepth = select(0.0, expectedSum / max(coverage, 1.0e-10), coverage > 0.0);
    textureStore(nhtAux, vec2u(px, py), vec4f(expectedDepth, coverage, hitDepth, 0.0));
}
`;

/**
 * Converts the FP16 decoder weights (per layer, per output neuron, input pairs) to FP32, transposed
 * to input-major rows of the output neurons, as the decoder stages them.
 */
export const computeGsplatNhtWeightsSource = /* wgsl */`
var<storage, read> weights: array<u32>;
var<storage, read_write> weightsF32: array<f32>;

// per layer: inputs, outputs, offset of the FP16 weights in words, offset of the FP32 weights
const LAYERS = array<vec4u, 4>(vec4u(48u, 128u, 0u, 0u), vec4u(128u, 128u, 3072u, 6144u), vec4u(128u, 128u, 11264u, 22528u), vec4u(128u, 16u, 19456u, 38912u));

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
    var word = id.x;
    for (var l = 0u; l < 4u; l++) {
        let layer = LAYERS[l];
        let words = layer.x * layer.y / 2u;
        if (word < words) {
            let neuron = word / (layer.x / 2u);
            let input = (word % (layer.x / 2u)) * 2u;
            let w = unpack2x16float(weights[layer.z + word]);
            weightsF32[layer.w + input * layer.y + neuron] = w.x;
            weightsF32[layer.w + (input + 1u) * layer.y + neuron] = w.y;
            return;
        }
        word -= words;
    }
}
`;

/**
 * The decoder and the sRGB encoding of a band of pixels, fused: the activations of a tile of pixels
 * (64, 32 or 16, as the workgroup memory of the device allows) stay in workgroup memory through the four fully connected layers, with FP16 inputs and
 * weights, an FP32 accumulator rounded to FP16 after each tile of 16 inputs (as the native tensor
 * core inference does), ReLU on the hidden layers and a sigmoid on the output.
 *
 * Each thread of a hidden layer accumulates 4 pixels by 8 neurons in registers, with fused
 * multiply-adds in the order of the inputs: the arithmetic of the native accumulation.
 */
export const computeGsplatNhtDecodeSource = /* wgsl */`
${nhtHalfSource}
${nhtFeatureWords}
// width, rows of the band, first pixel row of the band, unused
uniform nhtDense: vec4u;

var<storage, read> features: array<u32>;
var<storage, read> weightsF32: array<vec4f>;
var nhtColor: texture_storage_2d<rgba8unorm, write>;

// pixels of a tile, its vectors of 4 pixels, and the threads: 4 pixels by 8 neurons each
const TILE_PX: u32 = {TILE_PX}u;
const TILE_VECTORS: u32 = TILE_PX / 4u;
const THREADS: u32 = TILE_VECTORS * 16u;
// a tile is a block of pixels BLOCK_W wide, whose activations are zero for more inputs alike than
// a row of pixels
const BLOCK_W: u32 = 8u;
const BLOCK_H: u32 = TILE_PX / BLOCK_W;
const PREFETCH: u32 = 512u / THREADS;

// activations, input-major: 4 consecutive pixels of an input per vector (128 inputs)
var<workgroup> activations: array<vec4f, 128u * TILE_VECTORS>;
// the weights of a tile of 16 inputs, input-major: 4 consecutive neurons per vector
var<workgroup> weightTile: array<vec4f, 512>;
#ifdef NHT_SPARSE
// two masks of the 128 inputs nonzero for a pixel of the tile, written and read by alternate layers
// (left out where the workgroup memory holds only the smallest tile)
var<workgroup> liveMask: array<atomic<u32>, 8>;
#endif

fn srgb(value: vec3f) -> vec3f {
    let c = clamp(value, vec3f(0.0), vec3f(1.0));
    return select(1.055 * pow(c, vec3f(1.0 / 2.4)) - 0.055, 12.92 * c, c <= vec3f(0.0031308));
}

// a hidden layer of 128 neurons over the activations, in place; offset of its weights in vectors
fn hiddenLayer(inputs: u32, offset: u32, lane: u32, maskIn: u32, maskOut: u32) {
    let pg = lane % TILE_VECTORS;
    let ng = lane / TILE_VECTORS;
    #ifdef NHT_SPARSE
    var live: array<u32, 4>;
    for (var j = 0u; j < 4u; j++) { live[j] = atomicLoad(&liveMask[maskIn + j]); }
    if (lane < 4u) { atomicStore(&liveMask[maskOut + lane], 0u); }
    #endif
    // for each of the thread's 4 pixels, its 8 neurons as two vectors
    var acc: array<vec4f, 8>;
    // the next weight tile, prefetched into registers while the current one is used
    var pending: array<vec4f, PREFETCH>;
    for (var j = 0u; j < PREFETCH; j++) { pending[j] = weightsF32[offset + lane + j * THREADS]; }
    for (var k = 0u; k < inputs; k += 16u) {
        for (var j = 0u; j < PREFETCH; j++) { weightTile[lane + j * THREADS] = pending[j]; }
        workgroupBarrier();
        if (k + 16u < inputs) {
            for (var j = 0u; j < PREFETCH; j++) { pending[j] = weightsF32[offset + (k + 16u) * 32u + lane + j * THREADS]; }
        }
        // the inputs zero for every pixel of the tile (after ReLU, mostly) are skipped: their products
        // add nothing, so the sums are unchanged but for the sign of a zero
        #ifdef NHT_SPARSE
        var m = (live[k / 32u] >> (k % 32u)) & 0xffffu;
        loop {
            if (m == 0u) { break; }
            let i = firstTrailingBit(m);
            m &= m - 1u;
        #else
        for (var i = 0u; i < 16u; i++) {
        #endif
            let a = activations[(k + i) * TILE_VECTORS + pg];
            let w0 = weightTile[i * 32u + ng * 2u];
            let w1 = weightTile[i * 32u + ng * 2u + 1u];
            acc[0] = fma(vec4f(a.x), w0, acc[0]);
            acc[1] = fma(vec4f(a.x), w1, acc[1]);
            acc[2] = fma(vec4f(a.y), w0, acc[2]);
            acc[3] = fma(vec4f(a.y), w1, acc[3]);
            acc[4] = fma(vec4f(a.z), w0, acc[4]);
            acc[5] = fma(vec4f(a.z), w1, acc[5]);
            acc[6] = fma(vec4f(a.w), w0, acc[6]);
            acc[7] = fma(vec4f(a.w), w1, acc[7]);
        }
        // the native inference rounds its FP16 accumulator after each tile of 16 inputs
        for (var n = 0u; n < 8u; n++) {
            acc[n] = nhtRound16v4(acc[n]);
        }
        workgroupBarrier();
    }
    // ReLU, written in place once all the threads have read the inputs
    for (var n = 0u; n < 8u; n++) {
        acc[n] = max(acc[n], vec4f(0.0));
    }
    #ifdef NHT_SPARSE
    // mark the thread's neurons nonzero for any of its pixels
    var bits = 0u;
    for (var h = 0u; h < 2u; h++) {
        let nz = (acc[h] + acc[2u + h] + acc[4u + h] + acc[6u + h]) > vec4f(0.0);
        for (var c = 0u; c < 4u; c++) {
            if (nz[c]) { bits |= 1u << (h * 4u + c); }
        }
    }
    atomicOr(&liveMask[maskOut + ng / 4u], bits << ((ng % 4u) * 8u));
    #endif
    for (var h = 0u; h < 2u; h++) {
        for (var c = 0u; c < 4u; c++) {
            activations[(ng * 8u + h * 4u + c) * TILE_VECTORS + pg] = vec4f(acc[h][c], acc[2u + h][c], acc[4u + h][c], acc[6u + h][c]);
        }
    }
    workgroupBarrier();
}

@compute @workgroup_size(THREADS)
fn main(@builtin(workgroup_id) block: vec3u, @builtin(local_invocation_index) lane: u32) {
    let blocksX = (uniform.nhtDense.x + BLOCK_W - 1u) / BLOCK_W;
    let blockIndex = block.y * 65535u + block.x;
    let origin = vec2u((blockIndex % blocksX) * BLOCK_W, (blockIndex / blocksX) * BLOCK_H);

    #ifdef NHT_SPARSE
    if (lane < 8u) { atomicStore(&liveMask[lane], 0u); }
    workgroupBarrier();
    #endif
    // stage the 48 input features: per job, 4 consecutive pixels of one word (two inputs), the
    // words past the stored ones the constant inputs of 1
    for (var e = lane; e < TILE_VECTORS * 24u; e += THREADS) {
        let quad = e % TILE_VECTORS;
        let word = e / TILE_VECTORS;
        var lo = vec4f(0.0);
        var hi = vec4f(0.0);
        for (var p = 0u; p < 4u; p++) {
            let q = quad * 4u + p;
            let xy = origin + vec2u(q % BLOCK_W, q / BLOCK_W);
            if (xy.x < uniform.nhtDense.x && xy.y < uniform.nhtDense.y) {
                var v = vec2f(1.0);
                if (word < FEATURE_WORDS) {
                    v = unpack2x16float(features[(xy.y * uniform.nhtDense.x + xy.x) * FEATURE_WORDS + word]);
                }
                lo[p] = v.x;
                hi[p] = v.y;
            }
        }
        #ifdef NHT_SPARSE
        let liveBits = select(0u, 1u, any(lo != vec4f(0.0))) | select(0u, 2u, any(hi != vec4f(0.0)));
        if (liveBits != 0u) { atomicOr(&liveMask[word / 16u], liveBits << ((2u * word) % 32u)); }
        #endif
        activations[(2u * word) * TILE_VECTORS + quad] = lo;
        activations[(2u * word + 1u) * TILE_VECTORS + quad] = hi;
    }
    workgroupBarrier();

    hiddenLayer(48u, 0u, lane, 0u, 4u);
    hiddenLayer(128u, 1536u, lane, 4u, 0u);
    hiddenLayer(128u, 5632u, lane, 0u, 4u);

    // output layer: the 3 color neurons (of 16) of a pixel per thread
    for (var px = lane; px < TILE_PX; px += THREADS) {
        var acc = vec4f(0.0);
        for (var k = 0u; k < 128u; k += 16u) {
            for (var i = 0u; i < 16u; i++) {
                let a = activations[(k + i) * TILE_VECTORS + px / 4u][px % 4u];
                acc = fma(vec4f(a), weightsF32[9728u + (k + i) * 4u], acc);
            }
            acc = nhtRound16v4(acc);
        }
        let exp16 = nhtRound16v4(exp(-acc));
        let rgb = nhtRound16v4(vec4f(1.0) / nhtRound16v4(vec4f(1.0) + exp16)).xyz;
        let xy = origin + vec2u(px % BLOCK_W, px / BLOCK_W);
        if (xy.x < uniform.nhtDense.x && xy.y < uniform.nhtDense.y) {
            textureStore(nhtColor, vec2u(xy.x, xy.y + uniform.nhtDense.z), vec4f(srgb(rgb), 1.0));
        }
    }
}
`;
