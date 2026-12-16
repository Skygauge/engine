import { expect } from 'chai';

import { GSplatNhtData } from '../../src/scene/gsplat-nht/gsplat-nht-data.js';

/**
 * Builds a native NHT container for a number of splats with a given header patch.
 *
 * @param {number} count - The number of splats.
 * @param {object} [patch] - Header fields to override.
 * @returns {ArrayBuffer} The container.
 */
const container = (count, patch = {}) => {
    const header = {
        format: 'nht',
        version: 1,
        count,
        geometry: { offset: 0, bytes: count * 64 },
        phase: { offset: count * 64, bytes: count * 96 },
        decoder: { offset: count * 160, bytes: 81920, layers: [[48, 128], [128, 128], [128, 128], [128, 16]] },
        features: { inputs: 48, ray_dir_scale: 3 },
        raster: { near: 0.05, far: 300, tile: 16 },
        ...patch
    };
    let json = JSON.stringify(header);
    json += ' '.repeat((16 - ((8 + json.length) % 16)) % 16);
    const base = 8 + json.length;
    const buffer = new ArrayBuffer(base + count * 160 + 81920);
    const view = new DataView(buffer);
    view.setUint32(0, 0x3154484e, true);
    view.setUint32(4, json.length, true);
    new Uint8Array(buffer, 8, json.length).set(new TextEncoder().encode(json));
    const geometry = new Float32Array(buffer, base, count * 16);
    for (let i = 0; i < count; i++) {
        geometry.set([i, 2 * i, -i, 0.5], i * 16);
    }
    return buffer;
};

describe('GSplatNhtData', function () {

    it('parses the geometry, phases and decoder of a native NHT container', function () {
        const data = new GSplatNhtData(container(3));
        expect(data.count).to.equal(3);
        expect(data.geometry.length).to.equal(48);
        expect(data.phase.length).to.equal(72);
        expect(data.weights.length).to.equal(20480);
        expect(Array.from(data.geometry.subarray(16, 20))).to.deep.equal([1, 2, -1, 0.5]);
        expect(data.raster).to.deep.equal({ near: 0.05, far: 300, tile: 16 });
    });

    it('rejects a buffer without the NHT1 magic', function () {
        expect(() => new GSplatNhtData(new ArrayBuffer(64))).to.throw(/magic/);
    });

    it('rejects a decoder layout other than the native 48-128-128-128-16', function () {
        const bad = container(2, { decoder: { offset: 320, bytes: 81920, layers: [[48, 64], [64, 16]] } });
        expect(() => new GSplatNhtData(bad)).to.throw(/Unsupported/);
    });

    it('rejects a truncated container', function () {
        const full = container(4);
        expect(() => new GSplatNhtData(full.slice(0, full.byteLength - 100))).to.throw(/truncated/);
    });
});
