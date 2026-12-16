/**
 * The source of the worker binning the splats of a native NHT resource into 16x16 pixel tiles for the
 * WebGL 2 renderer, which has no compute shaders. It projects each splat with the unscented transform
 * of the native renderer, culls it, sorts the visible splats by depth (stable, the index breaks ties)
 * and writes, per tile, the depth ordered list of splats covering it:
 * `[tile starts..., end, splat ids...]`.
 *
 * The function is stringified into the worker, so it must be self contained.
 *
 * @param {object} port - The worker message port.
 * @ignore
 */
function GSplatNhtBinWorker(port) {
    const TILE = 16;
    const UT_REST = 1 / 0.06;
    let geometry = null;

    const bin = ({ eye, right, down, forward, optics, width, height, near, far, minRadius }) => {
        const [fx, fy, cx, cy] = optics;
        const nx = Math.ceil(width / TILE), ny = Math.ceil(height / TILE);
        const tiles = nx * ny;
        const count = geometry.length / 16;
        const counts = new Uint32Array(tiles);
        const xBounds = new Uint32Array(count);
        const yBounds = new Uint32Array(count);
        const depth = new Float32Array(count);
        const depthBits = new Uint32Array(depth.buffer);
        const visible = new Uint32Array(count);
        const px = new Float64Array(7), py = new Float64Array(7);
        const positive = new Uint8Array(7);
        positive[0] = 1;
        let total = 0, used = 0;
        for (let id = 0, p = 0; id < count; id++, p += 16) {
            const x = geometry[p] - eye[0], y = geometry[p + 1] - eye[1], z = geometry[p + 2] - eye[2];
            const u = x * right[0] + y * right[1] + z * right[2];
            const v = x * down[0] + y * down[1] + z * down[2];
            const w = x * forward[0] + y * forward[1] + z * forward[2];
            if (w < near || w > far) continue;
            px[0] = fx * u / w + cx;
            py[0] = fy * v / w + cy;
            for (let axis = 0; axis < 3; axis++) {
                const offset = p + (axis + 1) * 4;
                const scale = geometry[offset + 3];
                const sx = geometry[offset] * scale, sy = geometry[offset + 1] * scale, sz = geometry[offset + 2] * scale;
                const su = sx * right[0] + sy * right[1] + sz * right[2];
                const sv = sx * down[0] + sy * down[1] + sz * down[2];
                const sw = sx * forward[0] + sy * forward[1] + sz * forward[2];
                const plus = w + sw, minus = w - sw;
                positive[axis + 1] = plus > 0;
                positive[axis + 4] = minus > 0;
                px[axis + 1] = plus > 0 ? fx * (u + su) / plus + cx : 0;
                py[axis + 1] = plus > 0 ? fy * (v + sv) / plus + cy : 0;
                px[axis + 4] = minus > 0 ? fx * (u - su) / minus + cx : 0;
                py[axis + 4] = minus > 0 ? fy * (v - sv) / minus + cy : 0;
            }
            let mx = -99 * px[0], my = -99 * py[0], inside = false;
            for (let i = 0; i < 7; i++) {
                inside ||= positive[i] && px[i] >= -0.1 * width && px[i] < 1.1 * width && py[i] >= -0.1 * height && py[i] < 1.1 * height;
                if (i > 0) {
                    mx += UT_REST * px[i];
                    my += UT_REST * py[i];
                }
            }
            if (!inside || !Number.isFinite(mx + my)) continue;
            let xx = 0, xy = 0, yy = 0;
            for (let i = 0; i < 7; i++) {
                const dx = px[i] - mx, dy = py[i] - my;
                const weight = i === 0 ? -96.01 : UT_REST;
                xx += weight * dx * dx;
                xy += weight * dx * dy;
                yy += weight * dy * dy;
            }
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
            const x0 = Math.max(0, Math.floor((mx - rx) / TILE)), x1 = Math.min(nx, Math.ceil((mx + rx) / TILE));
            const y0 = Math.max(0, Math.floor((my - ry) / TILE)), y1 = Math.min(ny, Math.ceil((my + ry) / TILE));
            if (x0 >= x1 || y0 >= y1) continue;
            depth[id] = w;
            visible[used++] = id;
            xBounds[id] = x0 | (x1 << 16);
            yBounds[id] = y0 | (y1 << 16);
            total += (x1 - x0) * (y1 - y0);
            for (let ty = y0; ty < y1; ty++) {
                for (let tx = x0; tx < x1; tx++) counts[ty * nx + tx]++;
            }
        }

        // stable LSD radix sort by depth, the index order breaks equal depth ties
        const histogram = new Uint32Array(65536);
        const scratch = new Uint32Array(used);
        for (const [shift, source, target] of [[0, visible, scratch], [16, scratch, visible]]) {
            histogram.fill(0);
            for (let i = 0; i < used; i++) histogram[(depthBits[source[i]] >>> shift) & 65535]++;
            let offset = 0;
            for (let i = 0; i < histogram.length; i++) {
                const length = histogram[i];
                histogram[i] = offset;
                offset += length;
            }
            for (let i = 0; i < used; i++) {
                const id = source[i], key = (depthBits[id] >>> shift) & 65535;
                target[histogram[key]++] = id;
            }
        }

        const data = new Uint32Array(tiles + 1 + total);
        let start = tiles + 1;
        for (let t = 0; t < tiles; t++) {
            data[t] = start;
            start += counts[t];
            counts[t] = data[t];
        }
        data[tiles] = start;
        for (let i = 0; i < used; i++) {
            const id = visible[i];
            const x0 = xBounds[id] & 65535, x1 = xBounds[id] >>> 16;
            const y0 = yBounds[id] & 65535, y1 = yBounds[id] >>> 16;
            for (let ty = y0; ty < y1; ty++) {
                for (let tx = x0; tx < x1; tx++) data[counts[ty * nx + tx]++] = id;
            }
        }
        return { data, tilesX: nx, visible: used, pairs: total };
    };

    port.addEventListener('message', (message) => {
        const msg = message.data ?? message;
        if (msg.geometry) {
            geometry = new Float32Array(msg.geometry);
            return;
        }
        const started = performance.now();
        const result = bin(msg.view);
        port.postMessage({ id: msg.id, data: result.data.buffer, tilesX: result.tilesX, visible: result.visible, pairs: result.pairs, binMs: performance.now() - started }, [result.data.buffer]);
    });
    port.start?.();
}

export { GSplatNhtBinWorker };
