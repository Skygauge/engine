/**
 * The parsed contents of a native Neural Harmonic Textures (NHT) container (`.nht`).
 *
 * The container holds the native NHT payload without conversion:
 *
 * - bytes 0-3: the magic `NHT1`
 * - bytes 4-7: the byte length of the JSON header (little endian)
 * - the UTF-8 JSON header, padded so the payload starts at a multiple of 16 bytes
 * - the payload: the geometry (per splat, 4 x vec4 FP32: the mean and opacity, then the three rows
 * of the local frame scaled by the reciprocal scales, each with the unscented transform offset), the
 * harmonic phases (per splat, 4 vertices x 12 FP16 values) and the decoder weights (FP16).
 *
 * @ignore
 */
class GSplatNhtData {
    /**
     * The JSON header.
     *
     * @type {object}
     */
    header;

    /** @type {number} */
    count;

    /**
     * Per splat, 16 floats.
     *
     * @type {Float32Array}
     */
    geometry;

    /**
     * Per splat, 24 words of two FP16 values.
     *
     * @type {Uint32Array}
     */
    phase;

    /**
     * The decoder weights, as words of two FP16 values.
     *
     * @type {Uint32Array}
     */
    weights;

    /**
     * @param {ArrayBuffer} buffer - The container bytes.
     */
    constructor(buffer) {
        const view = new DataView(buffer);
        if (buffer.byteLength < 8 || view.getUint32(0, true) !== 0x3154484e) {
            throw new Error('Not a native NHT container: the NHT1 magic is missing');
        }
        const headerBytes = view.getUint32(4, true);
        const header = JSON.parse(new TextDecoder().decode(new Uint8Array(buffer, 8, headerBytes)));
        const base = 8 + headerBytes;
        const count = header.count;
        const { geometry, phase, decoder } = header;
        const layers = decoder?.layers;
        if (header.format !== 'nht' || header.version !== 1 || !(count > 0) ||
            geometry.bytes !== count * 64 || phase.bytes !== count * 96 ||
            JSON.stringify(layers) !== '[[48,128],[128,128],[128,128],[128,16]]' || decoder.bytes !== 40960 * 2 ||
            header.features?.inputs !== 48 || header.features?.ray_dir_scale !== 3) {
            throw new Error('Unsupported native NHT layout: expected 48 harmonic features and a 48-128-128-128-16 decoder');
        }
        if (base % 16 !== 0 || base + decoder.offset + decoder.bytes > buffer.byteLength) {
            throw new Error('The native NHT container is truncated');
        }
        this.header = header;
        this.count = count;
        this.geometry = new Float32Array(buffer, base + geometry.offset, count * 16);
        this.phase = new Uint32Array(buffer, base + phase.offset, count * 24);
        this.weights = new Uint32Array(buffer, base + decoder.offset, decoder.bytes / 4);
    }

    /**
     * Raster settings of the native renderer.
     *
     * @type {{near: number, far: number, tile: number}}
     */
    get raster() {
        const r = this.header.raster ?? {};
        return { near: r.near ?? 0.05, far: r.far ?? 300, tile: r.tile ?? 16 };
    }
}

export { GSplatNhtData };
