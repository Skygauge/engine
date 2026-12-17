/**
 * The source of the workers binning the splats of a native NHT resource into 16x16 pixel tiles for
 * the WebGL 2 renderer, which has no compute shaders. They project each splat with the unscented
 * transform of the native renderer, cull it, sort the visible splats by depth (stable, the index
 * breaks ties) and write, per tile, the depth ordered list of splats covering it:
 * `[tile starts..., end, splat ids...]`.
 *
 * The worker created by the renderer coordinates. It deals the splats in blocks to helper workers
 * running the same source, which project them; it merges and sorts their visible splats, and the
 * helpers then write the lists of bands of tile rows. The result is posted as the parts of the
 * array with their offsets. Without nested workers, the coordinator does all the work.
 *
 * With boxes, a list entry holds the splat id in its low 24 bits and, in its high 8 bits, the 4x4
 * pixel blocks of the tile (first and last column, first and last row, 2 bits each) which can be in
 * the screen box of the splat: the box of the ellipsoid of the points where its ray evaluation
 * reaches an alpha of 1/255, grown by a margin, so the renderer can skip the splat in the other
 * blocks without changing a pixel.
 *
 * The function is stringified into the worker, so it must be self contained.
 *
 * @param {object} port - The worker message port.
 * @ignore
 */
function GSplatNhtBinWorker(port) {
    const TILE = 16;
    const UT_REST = 1 / 0.06;

    // splats dealt round robin to the helpers in blocks of this many
    const BLOCK = 4096;

    // the splats of this worker: the geometry of its blocks, and per splat its scaled axes (exact in
    // double precision) and the distance of the farthest sigma point from the mean
    let geometry = null;
    let axes = null;
    let radius = null;

    // the first global id of each block of this worker
    let blockIds = null;

    // whether the list entries hold the blocks of the screen boxes
    let boxes = false;

    // a box covering the screen, and an empty one, as first | last << 16
    const FULL_BOX = 65535 << 16;
    const EMPTY_BOX = 65535;

    const setGeometry = (buffer, ids, withBoxes) => {
        geometry = new Float32Array(buffer);
        blockIds = ids;
        boxes = withBoxes;
        radius = new Float64Array(geometry.length / 16);
        axes = new Float64Array(radius.length * 9);
        for (let i = 0, p = 0; i < radius.length; i++, p += 16) {
            let max = 0;
            for (let axis = 0; axis < 3; axis++) {
                const offset = p + (axis + 1) * 4, scale = geometry[offset + 3];
                for (let k = 0; k < 3; k++) axes[i * 9 + axis * 3 + k] = geometry[offset + k] * scale;
                max = Math.max(max, Math.hypot(geometry[offset], geometry[offset + 1], geometry[offset + 2]) * Math.abs(scale));
            }
            radius[i] = max;
        }
    };

    // Projects the splats of this worker. Returns the number of visible splats and of splats per
    // tile, and the visible splats in id order for the partition.
    const project = ({ eye, right, down, forward, optics, width, height, near, far, minRadius }) => {
        const [fx, fy, cx, cy] = optics;
        const nx = Math.ceil(width / TILE), ny = Math.ceil(height / TILE);
        const count = geometry.length / 16;
        const counts = new Uint32Array(nx * ny);
        const ids = new Uint32Array(count);
        const depth = new Float32Array(count);
        const xBounds = new Uint32Array(count);
        const yBounds = new Uint32Array(count);
        const xBoxes = new Uint32Array(boxes ? count : 0);
        const yBoxes = new Uint32Array(boxes ? count : 0);
        const blockEnds = new Uint32Array(blockIds.length);

        const [e0, e1, e2] = eye, [r0, r1, r2] = right, [d0, d1, d2] = down, [f0, f1, f2] = forward;
        const xLow = -0.1 * width, xHigh = 1.1 * width, yLow = -0.1 * height, yHigh = 1.1 * height;
        let used = 0;

        // The pixels whose rays can reach an alpha of 1/255 for a splat: the rays meeting the
        // ellipsoid |M (X - mean)| <= k of the whitening matrix M (the rows of the geometry), with
        // k = sqrt(2 ln(255 opacity)), grown for the rounding of the renderer. Its outline is the conic
        // of the dual quadric K (k^2 S - m m^T) K^T, S = (M^-1)(M^-1)^T and m the mean in camera space,
        // and the box is from its tangents x = a, y = b. Sets boxX and boxY, the pixel columns and rows
        // as first | last << 16, to full boxes when the ellipsoid crosses the camera plane.
        let boxX = FULL_BOX, boxY = FULL_BOX;
        const box = (p, x, y, z, u, v, w) => {
            const opacity = geometry[p + 3];
            if (!(opacity * 255 > 1)) {
                boxX = boxY = EMPTY_BOX;
                return;
            }
            const l00 = geometry[p + 4], l01 = geometry[p + 5], l02 = geometry[p + 6];
            const l10 = geometry[p + 8], l11 = geometry[p + 9], l12 = geometry[p + 10];
            const l20 = geometry[p + 12], l21 = geometry[p + 13], l22 = geometry[p + 14];
            // the inverse of M from its adjugate, then B = A M^-1 for the camera axes A
            const c00 = l11 * l22 - l12 * l21, c01 = l02 * l21 - l01 * l22, c02 = l01 * l12 - l02 * l11;
            const c10 = l12 * l20 - l10 * l22, c11 = l00 * l22 - l02 * l20, c12 = l02 * l10 - l00 * l12;
            const c20 = l10 * l21 - l11 * l20, c21 = l01 * l20 - l00 * l21, c22 = l00 * l11 - l01 * l10;
            const inv = 1 / (l00 * c00 + l01 * c10 + l02 * c20);
            const b00 = (r0 * c00 + r1 * c10 + r2 * c20) * inv, b01 = (r0 * c01 + r1 * c11 + r2 * c21) * inv, b02 = (r0 * c02 + r1 * c12 + r2 * c22) * inv;
            const b10 = (d0 * c00 + d1 * c10 + d2 * c20) * inv, b11 = (d0 * c01 + d1 * c11 + d2 * c21) * inv, b12 = (d0 * c02 + d1 * c12 + d2 * c22) * inv;
            const b20 = (f0 * c00 + f1 * c10 + f2 * c20) * inv, b21 = (f0 * c01 + f1 * c11 + f2 * c21) * inv, b22 = (f0 * c02 + f1 * c12 + f2 * c22) * inv;
            const suu = b00 * b00 + b01 * b01 + b02 * b02, svv = b10 * b10 + b11 * b11 + b12 * b12, sww = b20 * b20 + b21 * b21 + b22 * b22;
            const suw = b00 * b20 + b01 * b21 + b02 * b22, svw = b10 * b20 + b11 * b21 + b12 * b22;
            // the margin covers the FP32 rounding of the renderer, which grows with the whitened
            // distance of the eye
            const eyeDistance = Math.hypot(l00 * x + l01 * y + l02 * z, l10 * x + l11 * y + l12 * z, l20 * x + l21 * y + l22 * z);
            const k = 1.05 * Math.sqrt(2 * Math.log(255 * opacity)) + 0.1 + 1e-6 * eyeDistance;
            const kk = k * k;
            const mww = kk * sww - w * w;
            if (!(mww < 0)) {
                boxX = boxY = FULL_BOX;
                return;
            }
            const muu = kk * suu - u * u, muw = kk * suw - u * w, mvv = kk * svv - v * v, mvw = kk * svw - v * w;
            const cx13 = fx * muw + cx * mww, cx11 = fx * fx * muu + 2 * fx * cx * muw + cx * cx * mww;
            const cy13 = fy * mvw + cy * mww, cy11 = fy * fy * mvv + 2 * fy * cy * mvw + cy * cy * mww;
            const dx = cx13 * cx13 - cx11 * mww, dy = cy13 * cy13 - cy11 * mww;
            if (!(dx >= 0 && dy >= 0)) {
                boxX = boxY = FULL_BOX;
                return;
            }
            const sx = Math.sqrt(dx), sy = Math.sqrt(dy);
            // the pixels whose centers (+0.5) are in the box, and one more on each side
            const px0 = Math.floor((cx13 + sx) / mww - 0.5) - 1, px1 = Math.ceil((cx13 - sx) / mww - 0.5) + 1;
            const py0 = Math.floor((cy13 + sy) / mww - 0.5) - 1, py1 = Math.ceil((cy13 - sy) / mww - 0.5) + 1;
            if (!Number.isFinite(px0 + px1 + py0 + py1)) {
                boxX = boxY = FULL_BOX;
                return;
            }
            boxX = px1 < 0 || px0 >= width ? EMPTY_BOX : Math.max(0, px0) | (Math.min(width - 1, px1) << 16);
            boxY = py1 < 0 || py0 >= height ? EMPTY_BOX : Math.max(0, py0) | (Math.min(height - 1, py1) << 16);
        };

        // The sigma points are visible only inside the planes through the eye bounding the image grown
        // by 10%. A splat whose sigma point sphere is wholly outside one is culled before its
        // projection (the margin keeps the test conservative under rounding).
        const xMin = cx + 0.1 * width, xMax = cx - 1.1 * width, yMin = cy + 0.1 * height, yMax = cy - 1.1 * height;
        const xMinNorm = Math.hypot(fx, xMin), xMaxNorm = Math.hypot(fx, xMax);
        const yMinNorm = Math.hypot(fy, yMin), yMaxNorm = Math.hypot(fy, yMax);
        for (let block = 0; block < blockIds.length; block++) {
            const first = block * BLOCK, last = Math.min(count, first + BLOCK), idOffset = blockIds[block] - first;
            for (let i = first, p = first * 16; i < last; i++, p += 16) {
                const x = geometry[p] - e0, y = geometry[p + 1] - e1, z = geometry[p + 2] - e2;
                const u = x * r0 + y * r1 + z * r2;
                const v = x * d0 + y * d1 + z * d2;
                const w = x * f0 + y * f1 + z * f2;
                if (w < near || w > far) continue;
                const r = radius[i] * 1.0001 + 1e-9;
                if (fx * u + xMin * w + r * xMinNorm < 0 || fx * u + xMax * w - r * xMaxNorm > 0 ||
                    fy * v + yMin * w + r * yMinNorm < 0 || fy * v + yMax * w - r * yMaxNorm > 0) continue;
                // the sigma points: the mean, then the mean plus and minus each scaled axis (the
                // operations keep the order of the native renderer, in double precision)
                const x0p = fx * u / w + cx, y0p = fy * v / w + cy;
                let inside = x0p >= xLow && x0p < xHigh && y0p >= yLow && y0p < yHigh;
                const a = i * 9;
                const a0 = axes[a], a1 = axes[a + 1], a2 = axes[a + 2];
                const b0 = axes[a + 3], b1 = axes[a + 4], b2 = axes[a + 5];
                const c0 = axes[a + 6], c1 = axes[a + 7], c2 = axes[a + 8];
                const au = a0 * r0 + a1 * r1 + a2 * r2, av = a0 * d0 + a1 * d1 + a2 * d2, aw = a0 * f0 + a1 * f1 + a2 * f2;
                const bu = b0 * r0 + b1 * r1 + b2 * r2, bv = b0 * d0 + b1 * d1 + b2 * d2, bw = b0 * f0 + b1 * f1 + b2 * f2;
                const cu = c0 * r0 + c1 * r1 + c2 * r2, cv = c0 * d0 + c1 * d1 + c2 * d2, cw = c0 * f0 + c1 * f1 + c2 * f2;
                const ap = w + aw, am = w - aw, bp = w + bw, bm = w - bw, cp = w + cw, cm = w - cw;
                const x1p = ap > 0 ? fx * (u + au) / ap + cx : 0, y1p = ap > 0 ? fy * (v + av) / ap + cy : 0;
                const x2p = bp > 0 ? fx * (u + bu) / bp + cx : 0, y2p = bp > 0 ? fy * (v + bv) / bp + cy : 0;
                const x3p = cp > 0 ? fx * (u + cu) / cp + cx : 0, y3p = cp > 0 ? fy * (v + cv) / cp + cy : 0;
                const x4p = am > 0 ? fx * (u - au) / am + cx : 0, y4p = am > 0 ? fy * (v - av) / am + cy : 0;
                const x5p = bm > 0 ? fx * (u - bu) / bm + cx : 0, y5p = bm > 0 ? fy * (v - bv) / bm + cy : 0;
                const x6p = cm > 0 ? fx * (u - cu) / cm + cx : 0, y6p = cm > 0 ? fy * (v - cv) / cm + cy : 0;
                inside ||= ap > 0 && x1p >= xLow && x1p < xHigh && y1p >= yLow && y1p < yHigh;
                inside ||= bp > 0 && x2p >= xLow && x2p < xHigh && y2p >= yLow && y2p < yHigh;
                inside ||= cp > 0 && x3p >= xLow && x3p < xHigh && y3p >= yLow && y3p < yHigh;
                inside ||= am > 0 && x4p >= xLow && x4p < xHigh && y4p >= yLow && y4p < yHigh;
                inside ||= bm > 0 && x5p >= xLow && x5p < xHigh && y5p >= yLow && y5p < yHigh;
                inside ||= cm > 0 && x6p >= xLow && x6p < xHigh && y6p >= yLow && y6p < yHigh;
                if (!inside) continue;
                let mx = -99 * x0p, my = -99 * y0p;
                mx += UT_REST * x1p;
                mx += UT_REST * x2p;
                mx += UT_REST * x3p;
                mx += UT_REST * x4p;
                mx += UT_REST * x5p;
                mx += UT_REST * x6p;
                my += UT_REST * y1p;
                my += UT_REST * y2p;
                my += UT_REST * y3p;
                my += UT_REST * y4p;
                my += UT_REST * y5p;
                my += UT_REST * y6p;
                if (!Number.isFinite(mx + my)) continue;
                let dx = x0p - mx, dy = y0p - my;
                let xx = -96.01 * dx * dx, xy = -96.01 * dx * dy, yy = -96.01 * dy * dy;
                dx = x1p - mx; dy = y1p - my;
                xx += UT_REST * dx * dx; xy += UT_REST * dx * dy; yy += UT_REST * dy * dy;
                dx = x2p - mx; dy = y2p - my;
                xx += UT_REST * dx * dx; xy += UT_REST * dx * dy; yy += UT_REST * dy * dy;
                dx = x3p - mx; dy = y3p - my;
                xx += UT_REST * dx * dx; xy += UT_REST * dx * dy; yy += UT_REST * dy * dy;
                dx = x4p - mx; dy = y4p - my;
                xx += UT_REST * dx * dx; xy += UT_REST * dx * dy; yy += UT_REST * dy * dy;
                dx = x5p - mx; dy = y5p - my;
                xx += UT_REST * dx * dx; xy += UT_REST * dx * dy; yy += UT_REST * dy * dy;
                dx = x6p - mx; dy = y6p - my;
                xx += UT_REST * dx * dx; xy += UT_REST * dx * dy; yy += UT_REST * dy * dy;
                const detOrig = xx * yy - xy * xy;
                xx += 0.3;
                yy += 0.3;
                const det = xx * yy - xy * xy;
                if (det <= 0 || xx < 0 || yy < 0) continue;
                const opacity = geometry[p + 3] * Math.sqrt(Math.max(0.005 ** 2, detOrig / det));
                if (opacity < 1 / 255) continue;
                const extent = Math.min(3.33, Math.sqrt(2 * Math.log(opacity * 255)));
                const traceHalf = (xx + yy) * 0.5;
                const eigen = traceHalf + Math.sqrt(Math.max(0.01, traceHalf ** 2 - det));
                const rx = Math.ceil(extent * Math.sqrt(Math.min(xx, eigen)));
                const ry = Math.ceil(extent * Math.sqrt(Math.min(yy, eigen)));
                if ((rx <= 0 && ry <= 0) || mx + rx <= 0 || mx - rx >= width || my + ry <= 0 || my - ry >= height) continue;
                if (Math.max(rx, ry) < minRadius) continue;
                let x0 = Math.max(0, Math.floor((mx - rx) / TILE)), x1 = Math.min(nx, Math.ceil((mx + rx) / TILE));
                let y0 = Math.max(0, Math.floor((my - ry) / TILE)), y1 = Math.min(ny, Math.ceil((my + ry) / TILE));
                if (x0 >= x1 || y0 >= y1) continue;
                if (boxes) {
                    // only the tiles meeting the screen box: the splat is skipped in the others
                    box(p, x, y, z, u, v, w);
                    if (boxX !== FULL_BOX) {
                        if (boxX === EMPTY_BOX || boxY === EMPTY_BOX) continue;
                        x0 = Math.max(x0, Math.floor((boxX & 65535) / TILE));
                        x1 = Math.min(x1, Math.floor((boxX >>> 16) / TILE) + 1);
                        y0 = Math.max(y0, Math.floor((boxY & 65535) / TILE));
                        y1 = Math.min(y1, Math.floor((boxY >>> 16) / TILE) + 1);
                        if (x0 >= x1 || y0 >= y1) continue;
                    }
                }
                ids[used] = i + idOffset;
                depth[used] = w;
                xBounds[used] = x0 | (x1 << 16);
                yBounds[used] = y0 | (y1 << 16);
                if (boxes) {
                    xBoxes[used] = boxX;
                    yBoxes[used] = boxY;
                }
                used++;
                for (let ty = y0; ty < y1; ty++) {
                    for (let tx = x0; tx < x1; tx++) counts[ty * nx + tx]++;
                }
            }
            blockEnds[block] = used;
        }

        return { counts, visible: used, state: { ny, used, ids, depth, xBounds, yBounds, xBoxes, yBoxes, blockEnds } };
    };

    // Returns, per band of tile rows, the projected splats covering it in id order (id, depth, tile
    // bounds and screen box) and their number at the end of each block.
    const partition = ({ ny, used, ids, depth, xBounds, yBounds, xBoxes, yBoxes, blockEnds }, bands) => {
        // the splats covering each band
        const bandCount = bands.length - 1;
        const bandOf = new Uint32Array(ny);
        for (let b = 0; b < bandCount; b++) bandOf.fill(b, bands[b], bands[b + 1]);
        const sizes = new Uint32Array(bandCount);
        for (let i = 0; i < used; i++) {
            const b1 = bandOf[(yBounds[i] >>> 16) - 1];
            for (let b = bandOf[yBounds[i] & 65535]; b <= b1; b++) sizes[b]++;
        }
        const depthBits = new Uint32Array(depth.buffer);
        const lists = Array.from(sizes, size => ({
            ids: new Uint32Array(size),
            depth: new Uint32Array(size),
            xBounds: new Uint32Array(size),
            yBounds: new Uint32Array(size),
            xBoxes: new Uint32Array(boxes ? size : 0),
            yBoxes: new Uint32Array(boxes ? size : 0),
            blockEnds: new Uint32Array(blockIds.length)
        }));
        const fill = new Uint32Array(bandCount);
        for (let block = 0, i = 0; block < blockIds.length; block++) {
            for (const end = blockEnds[block]; i < end; i++) {
                const b1 = bandOf[(yBounds[i] >>> 16) - 1];
                for (let b = bandOf[yBounds[i] & 65535]; b <= b1; b++) {
                    const list = lists[b], n = fill[b]++;
                    list.ids[n] = ids[i];
                    list.depth[n] = depthBits[i];
                    list.xBounds[n] = xBounds[i];
                    list.yBounds[n] = yBounds[i];
                    if (boxes) {
                        list.xBoxes[n] = xBoxes[i];
                        list.yBoxes[n] = yBoxes[i];
                    }
                }
            }
            for (let b = 0; b < bandCount; b++) lists[b].blockEnds[block] = fill[b];
        }
        return lists;
    };

    // Writes the lists of the tiles of rows [row0, row1), starting at offset `starts[0]` of the
    // result, from the splats covering them in id order: sorted by depth (stable, so the id order
    // breaks equal depth ties, as in a sort of all the visible splats).
    const scatter = ({ row0, row1, nx, starts, lists }) => {
        // the splats of the helpers in id order: the blocks were dealt round robin
        const count = lists.reduce((n, list) => n + list.ids.length, 0);
        const ids = new Uint32Array(count), depth = new Uint32Array(count);
        const xBounds = new Uint32Array(count), yBounds = new Uint32Array(count);
        const withBoxes = boxes;
        const xBoxes = new Uint32Array(withBoxes ? count : 0), yBoxes = new Uint32Array(withBoxes ? count : 0);
        const blocks = lists.reduce((n, list) => n + list.blockEnds.length, 0);
        for (let block = 0, n = 0; block < blocks; block++) {
            const list = lists[block % lists.length], index = Math.floor(block / lists.length);
            const from = index ? list.blockEnds[index - 1] : 0, to = list.blockEnds[index];
            ids.set(list.ids.subarray(from, to), n);
            depth.set(list.depth.subarray(from, to), n);
            xBounds.set(list.xBounds.subarray(from, to), n);
            yBounds.set(list.yBounds.subarray(from, to), n);
            if (withBoxes) {
                xBoxes.set(list.xBoxes.subarray(from, to), n);
                yBoxes.set(list.yBoxes.subarray(from, to), n);
            }
            n += to - from;
        }

        let order = new Uint32Array(count), scratch = new Uint32Array(count);
        for (let i = 0; i < count; i++) order[i] = i;
        const histogram = new Uint32Array(65536);
        for (const shift of [0, 16]) {
            histogram.fill(0);
            for (let i = 0; i < count; i++) histogram[(depth[i] >>> shift) & 65535]++;
            let offset = 0;
            for (let i = 0; i < histogram.length; i++) {
                const length = histogram[i];
                histogram[i] = offset;
                offset += length;
            }
            for (let i = 0; i < count; i++) {
                const index = order[i];
                scratch[histogram[(depth[index] >>> shift) & 65535]++] = index;
            }
            [order, scratch] = [scratch, order];
        }

        const offset = starts[0];
        const data = new Uint32Array(starts[starts.length - 1] - offset);
        const cursor = starts.subarray(0, starts.length - 1);
        for (let t = 0; t < cursor.length; t++) cursor[t] -= offset;
        for (let i = 0; i < count; i++) {
            const index = order[i], id = ids[index];
            const x0 = xBounds[index] & 65535, x1 = xBounds[index] >>> 16;
            const y0 = Math.max(row0, yBounds[index] & 65535), y1 = Math.min(row1, yBounds[index] >>> 16);
            if (withBoxes) {
                // the 4x4 pixel blocks of each tile in the screen box (first > last when none)
                const bx0 = xBoxes[index] & 65535, bx1 = xBoxes[index] >>> 16;
                const by0 = yBoxes[index] & 65535, by1 = yBoxes[index] >>> 16;
                for (let ty = y0; ty < y1; ty++) {
                    const row = (ty - row0) * nx;
                    const first = ty * TILE, rows = by0 > by1 || by1 < first || by0 >= first + TILE ? 3 :
                        (Math.max(0, by0 - first) >> 2) << 4 | (Math.min(TILE - 1, by1 - first) >> 2) << 6;
                    for (let tx = x0; tx < x1; tx++) {
                        const left = tx * TILE;
                        const columns = bx0 > bx1 || bx1 < left || bx0 >= left + TILE ? 3 :
                            (Math.max(0, bx0 - left) >> 2) | (Math.min(TILE - 1, bx1 - left) >> 2) << 2;
                        data[cursor[row + tx]++] = id | (rows === 3 ? 3 : columns === 3 ? 3 : columns | rows) << 24;
                    }
                }
                continue;
            }
            for (let ty = y0; ty < y1; ty++) {
                const row = (ty - row0) * nx;
                for (let tx = x0; tx < x1; tx++) data[cursor[row + tx]++] = id;
            }
        }
        return { offset, data };
    };

    // the helpers of the coordinator, each with a function sending a request and resolving with
    // the reply (a helper answers its requests in order)
    let helpers = null;

    const remote = (worker) => {
        const pending = [];
        worker.addEventListener('message', message => pending.shift()(message.data));
        return (request, transfer) => new Promise((resolve) => {
            pending.push(resolve);
            worker.postMessage(request, transfer);
        });
    };

    // the projections of this worker waiting for their partition, by job
    const projections = new Map();

    const handle = (msg) => {
        if (msg.type === 'project') {
            const { counts, visible, state } = project(msg.view);
            projections.set(msg.job, state);
            return { counts, visible };
        }
        if (msg.type === 'partition') {
            const lists = partition(projections.get(msg.job), msg.bands);
            projections.delete(msg.job);
            return { lists };
        }
        return scatter(msg);
    };

    const local = request => Promise.resolve(handle(request));

    let jobs = 0;

    const init = ({ geometry: buffer, source, workers, boxes: withBoxes }) => {
        const all = new Float32Array(buffer);
        const count = all.length / 16;
        const blocks = Math.ceil(count / BLOCK);
        const helperCount = typeof Worker !== 'undefined' && source ? Math.min(workers, blocks) : 1;
        if (helperCount <= 1) {
            setGeometry(buffer, Uint32Array.from({ length: blocks }, (_, b) => b * BLOCK), withBoxes);
            helpers = [local];
            return;
        }
        const url = URL.createObjectURL(new Blob([source], { type: 'application/javascript' }));
        helpers = [];
        for (let h = 0; h < helperCount; h++) {
            const ids = [];
            for (let b = h; b < blocks; b += helperCount) ids.push(b * BLOCK);
            const slice = new Float32Array(ids.reduce((n, id) => n + Math.min(BLOCK, count - id), 0) * 16);
            let p = 0;
            for (const id of ids) {
                const part = all.subarray(id * 16, Math.min(count, id + BLOCK) * 16);
                slice.set(part, p);
                p += part.length;
            }
            const worker = new Worker(url);
            worker.postMessage({ type: 'slice', geometry: slice.buffer, blockIds: Uint32Array.from(ids), boxes: withBoxes }, [slice.buffer]);
            helpers.push(remote(worker));
        }
    };

    const bin = async (view) => {
        const nx = Math.ceil(view.width / TILE), ny = Math.ceil(view.height / TILE);
        const tiles = nx * ny;
        const job = ++jobs;
        const projected = await Promise.all(helpers.map(call => call({ type: 'project', view, job })));

        // the tile starts
        const counts = new Uint32Array(tiles);
        for (const r of projected) {
            for (let t = 0; t < tiles; t++) counts[t] += r.counts[t];
        }
        const header = new Uint32Array(tiles + 1);
        let start = tiles + 1;
        for (let t = 0; t < tiles; t++) {
            header[t] = start;
            start += counts[t];
        }
        header[tiles] = start;
        const pairs = start - tiles - 1;
        const used = projected.reduce((n, r) => n + r.visible, 0);

        // bands of tile rows with similar numbers of pairs, one per helper
        const bandCount = Math.min(helpers.length, ny);
        const bands = new Uint32Array(bandCount + 1);
        for (let row = 1, b = 1; b < bandCount; row++) {
            if (row >= ny - (bandCount - b) || header[row * nx] - tiles - 1 >= pairs * b / bandCount) bands[b++] = row;
        }
        bands[bandCount] = ny;
        const partitions = await Promise.all(helpers.map(call => call({ type: 'partition', job, bands })));

        const parts = await Promise.all(Array.from({ length: bandCount }, (_, b) => {
            const starts = header.slice(bands[b] * nx, bands[b + 1] * nx + 1);
            const lists = partitions.map(r => r.lists[b]);
            const transfer = [starts.buffer];
            for (const list of lists) transfer.push(list.ids.buffer, list.depth.buffer, list.xBounds.buffer, list.yBounds.buffer, list.xBoxes.buffer, list.yBoxes.buffer, list.blockEnds.buffer);
            return helpers[b]({ type: 'scatter', row0: bands[b], row1: bands[b + 1], nx, starts, lists }, transfer);
        }));
        return { header, parts, length: start, tilesX: nx, visible: used, pairs };
    };

    port.addEventListener('message', (message) => {
        const msg = message.data ?? message;
        switch (msg.type) {
            case 'init':
                init(msg);
                break;
            case 'slice':
                setGeometry(msg.geometry, msg.blockIds, msg.boxes);
                break;
            case 'project': {
                const r = handle(msg);
                port.postMessage(r, [r.counts.buffer]);
                break;
            }
            case 'partition': {
                const r = handle(msg);
                const transfer = [];
                for (const list of r.lists) transfer.push(list.ids.buffer, list.depth.buffer, list.xBounds.buffer, list.yBounds.buffer, list.xBoxes.buffer, list.yBoxes.buffer, list.blockEnds.buffer);
                port.postMessage(r, transfer);
                break;
            }
            case 'scatter': {
                const r = handle(msg);
                port.postMessage(r, [r.data.buffer]);
                break;
            }
            case 'bin': {
                // jobs overlap: the helpers project a view while the last one is listed
                const started = performance.now();
                bin(msg.view).then((r) => {
                    port.postMessage({ id: msg.id, ...r, binMs: performance.now() - started },
                        [r.header.buffer, ...r.parts.map(part => part.data.buffer)]);
                });
                break;
            }
        }
    });
    port.start?.();
}

export { GSplatNhtBinWorker };
