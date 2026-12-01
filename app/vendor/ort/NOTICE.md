# ONNX Runtime Web 1.31.1

These three files are copied unchanged from the npm package
[`onnxruntime-web@1.31.1`](https://www.npmjs.com/package/onnxruntime-web)
(folder `dist/`). ONNX Runtime is (c) Microsoft Corporation and is released
under the MIT licence: https://github.com/microsoft/onnxruntime/blob/main/LICENSE

| File | SHA-256 |
|---|---|
| `ort.wasm.min.js` | `b8a78c408c40da65fdc8ba0846f7b2948e92a4c6d6b23cc8e4165e428ad95443` |
| `ort-wasm-simd-threaded.mjs` | `30ed0b5cd1182ede931fea448afb567d4dc705ec957af09f108a2be5f770dac3` |
| `ort-wasm-simd-threaded.wasm` | `4b884c203b0fa48d057be3332c65513ff85aa3c5bddd6946acc0fab7ecda001d` |

They are kept in the repository (not loaded from a CDN) because the app must
work with no internet connection, and because the Content-Security-Policy of
`index.html` forbids loading code from other servers.

To update: `npm pack onnxruntime-web@<version>`, unpack, copy the same three
files from `package/dist/`, update the version in `sw.js` (cache name) and in
this file, then run all tests.
