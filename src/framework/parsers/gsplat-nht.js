import { getFetchCredentials } from '../../platform/net/http.js';
import { GSplatNhtData } from '../../scene/gsplat-nht/gsplat-nht-data.js';
import { GSplatNhtResource } from '../../scene/gsplat-nht/gsplat-nht-resource.js';

/**
 * @import { AppBase } from '../app-base.js'
 * @import { Asset } from '../asset/asset.js'
 * @import { ResourceHandlerCallback } from '../handlers/handler.js'
 */

/**
 * Downloads the container, firing progress events on the asset.
 *
 * @param {string} url - The URL to load.
 * @param {Asset} [asset] - The asset, which may hold contents fetched by the application.
 * @returns {Promise<ArrayBuffer>} The bytes.
 */
const download = async (url, asset) => {
    const contents = await (asset?.file?.contents ?? fetch(url, { credentials: getFetchCredentials() }));
    if (contents instanceof ArrayBuffer) {
        return contents;
    }
    if (!contents.ok) {
        throw new Error(`Error loading native NHT splat ${url}: ${contents.status} ${contents.statusText}`);
    }
    const total = parseInt(contents.headers.get('content-length') ?? '0', 10);
    if (!contents.body?.getReader || !total) {
        const buffer = await contents.arrayBuffer();
        asset?.fire('progress', buffer.byteLength, buffer.byteLength);
        return buffer;
    }
    // stream into a buffer of the announced size, reporting progress
    const bytes = new Uint8Array(total);
    const reader = contents.body.getReader();
    let received = 0;
    while (true) {
        const { done, value } = await reader.read(); // eslint-disable-line no-await-in-loop
        if (done) break;
        bytes.set(value, received);
        received += value.byteLength;
        asset?.fire('progress', received, total);
    }
    return bytes.buffer;
};

/**
 * Parses native Neural Harmonic Textures containers (`.nht`) into a {@link GSplatNhtResource}. The
 * container holds the native NHT payload (anisotropic Gaussians, harmonic phases and the decoder)
 * unconverted, so the engine renders the native model.
 *
 * @ignore
 */
class GSplatNhtParser {
    /** @type {AppBase} */
    app;

    /**
     * @param {AppBase} app - The app instance.
     */
    constructor(app) {
        this.app = app;
    }

    canParse(context) {
        return context.ext === 'nht';
    }

    /**
     * @param {object|string} url - The URL of the resource to load.
     * @param {ResourceHandlerCallback} callback - The callback used when the resource is loaded or an
     * error occurs.
     * @param {Asset} [asset] - The asset.
     */
    load(url, callback, asset) {
        const loadUrl = typeof url === 'string' ? url : url.load;
        download(loadUrl, asset).then((buffer) => {
            callback(null, new GSplatNhtResource(this.app.graphicsDevice, new GSplatNhtData(buffer)));
        }).catch((err) => {
            callback(err instanceof Error ? err.message : String(err));
        });
    }
}

export { GSplatNhtParser };
