/* Reader for Nikon .nd2 files (version 3, the format of current NIS-Elements) in the browser.
 *
 * Mirrors the `nd2` Python package that the desktop Collagen Analyzer uses, so plane numbers (t, z) and pixel
 * values are the same on the iPad and on the computer:
 *   - chunk map at the end of the file (last 40 bytes: signature + offset of the map);
 *   - metadata in Nikon's "CLX lite variant" binary encoding (ImageAttributesLV!, ImageMetadataLV!,
 *     ImageMetadataSeqLV|0!);
 *   - frames in ImageDataSeq|<n>! chunks: 8-byte time stamp, then rows of `uiWidthBytes` bytes (uncompressed)
 *     or a zlib stream (lossless);
 *   - the experiment loops nest outermost first; the last loop varies fastest; positions (P), channels (C) and
 *     RGB samples keep index 0, like the desktop app.
 * Only the needed parts of a file are read (File.slice), so large stacks are fine on an iPad.
 * Legacy JPEG 2000 .nd2 files (version 1) and lossy-compressed files are not supported.
 */
(function (global) {
  "use strict";
  const MAGIC = 0x0ABECEDA, JP2_MAGIC = 0x0C000000;
  const CHUNKMAP_SIG = "ND2 CHUNK MAP SIGNATURE 0000001!";
  const LOOP_AXIS = { 1: "T", 2: "P", 3: "P", 4: "Z", 7: "U", 8: "T" };

  async function bytes(file, start, len) {
    return new Uint8Array(await file.slice(start, start + len).arrayBuffer());
  }
  const u64 = (dv, o) => dv.getUint32(o, true) + dv.getUint32(o + 4, true) * 4294967296;
  const ascii = (u8, a, b) => { let s = ""; for (let i = a; i < b; i++) s += String.fromCharCode(u8[i]); return s; };

  async function inflate(u8) {
    if (typeof DecompressionStream === "undefined") throw new Error("this browser cannot decompress (update iPadOS)");
    const ds = new DecompressionStream("deflate");
    const buf = await new Response(new Blob([u8]).stream().pipeThrough(ds)).arrayBuffer();
    return new Uint8Array(buf);
  }

  /* ---------- CLX lite variant ---------- */
  async function lite(u8, count = 1) {
    const dv = new DataView(u8.buffer, u8.byteOffset, u8.byteLength);
    let p = 0;
    const out = {};
    for (let n = 0; n < count && p < u8.length; n++) {
      const start = p, type = u8[p], nameLen = u8[p + 1]; p += 2;
      if (type === 76) {                                   // compressed: the rest is a zlib stream
        return lite(await inflate(u8.subarray(p + 10)));
      }
      if (type === 0 || type === 10) throw new Error("unknown metadata type " + type);
      let name = "";
      for (let i = 0; i < nameLen - 1; i++) name += String.fromCharCode(dv.getUint16(p + 2 * i, true));
      p += nameLen * 2;
      let v;
      switch (type) {
        case 1: v = u8[p] !== 0; p += 1; break;
        case 2: v = dv.getInt32(p, true); p += 4; break;
        case 3: v = dv.getUint32(p, true); p += 4; break;
        case 4: v = Number(dv.getBigInt64(p, true)); p += 8; break;
        case 5: case 7: v = u64(dv, p); p += 8; break;
        case 6: v = dv.getFloat64(p, true); p += 8; break;
        case 8: { let s = ""; while (p + 1 < u8.length) { const c = dv.getUint16(p, true); p += 2; if (!c) break; s += String.fromCharCode(c); } v = s; break; }
        case 9: { const size = u64(dv, p); p += 8; const raw = u8.subarray(p, p + size); p += size;
          v = Array.from(raw);
          if (raw.length >= 4 && (raw[0] === 76 || (raw[0] >= 1 && raw[0] <= 11 && raw[1] >= 2))) {
            try { const d = await lite(raw); if (Object.keys(d).length) v = d; } catch (_) { /* plain bytes */ }
          }
          break; }
        case 11: {
          const items = dv.getUint32(p, true), length = u64(dv, p + 4); p += 12;
          const end = start + length;
          const val = await lite(u8.subarray(p, end), items);
          p = end + items * 8;
          v = (Object.keys(val).length === 1 && "" in val) ? (Array.isArray(val[""]) ? val[""] : [val[""]]) : val;
          break; }
        default: v = null;
      }
      if (name === "" && name in out) { if (!Array.isArray(out[name])) out[name] = [out[name]]; out[name].push(v); }
      else out[name] = v;
    }
    return out;
  }
  const values = (x) => Array.isArray(x) ? x : x && typeof x === "object" ? Object.keys(x).sort().map((k) => x[k]) : [];

  /* ---------- experiment loops (as nd2's load_experiment) ---------- */
  function loopOf(exp) {
    const t = exp.eType || 0; let pars = exp.uLoopPars;
    if (!pars || typeof pars !== "object") return null;
    if (Array.isArray(pars)) pars = pars[0] || {};
    if (t === 1 || t === 4 || t === 7) return { type: t, count: pars.uiCount || 0, step: pars.dZStep || 0,
      low: pars.dZLow || 0, high: pars.dZHigh || 0 };
    if (t === 2) { let n = values(pars.Points).length; const valid = values(exp.pItemValid);
      if (valid.length) n = values(pars.Points).filter((_, i) => i < valid.length && valid[i]).length;
      return { type: 2, count: n }; }
    if (t === 8) { const valid = values(pars.pPeriodValid); let n = 0;
      values(pars.pPeriod).forEach((per, i) => { if (i < valid.length && valid[i]) n += per.uiCount || 0; });
      return { type: 8, count: n }; }
    if (t === 6) return { type: 6, count: 0 };
    return null;
  }
  function experiment(src, level = 0, dest = []) {
    const loop = loopOf(src);
    if (!loop || !loop.count) return dest;
    if (loop.type === 6) level -= 1;
    else if (!dest.length || dest[dest.length - 1].level < level) { loop.level = level; dest.push(loop); }
    else { const prev = dest[dest.length - 1];
      if (prev.level === level && prev.type === loop.type && prev.count < loop.count) { loop.level = level; dest[dest.length - 1] = loop; } }
    for (const item of values(src.ppNextLevelEx)) experiment(item.SLxExperiment || item, level + 1, dest);
    return dest;
  }

  /* ---------- open ---------- */
  async function open(file) {
    const head = await bytes(file, 0, 112), hv = new DataView(head.buffer);
    const magic = hv.getUint32(0, true);
    if (magic === JP2_MAGIC) throw new Error("this is an old JPEG 2000 .nd2 file; export it as TIFF in NIS-Elements, or use the computer");
    if (magic !== MAGIC) throw new Error("not an .nd2 file");
    const ver = ascii(head, 16 + 32, 16 + 32 + 6);
    if (!/^Ver[3-9]/.test(ver)) throw new Error(`.nd2 ${ver || "version"} is not supported here; use the computer`);
    const tail = await bytes(file, file.size - 40, 40), tv = new DataView(tail.buffer);
    if (ascii(tail, 0, 32) !== CHUNKMAP_SIG) throw new Error("the file is incomplete (no chunk map) — copy it again");
    const mapAt = u64(tv, 32);
    const mh = await bytes(file, mapAt, 16), mhv = new DataView(mh.buffer);
    if (mhv.getUint32(0, true) !== MAGIC) throw new Error("damaged chunk map");
    const mapData = await bytes(file, mapAt + 16 + mhv.getUint32(4, true), u64(mhv, 8)), mdv = new DataView(mapData.buffer);
    const chunks = {};
    let p = 0;
    while (p < mapData.length) {
      let e = p; while (e < mapData.length && mapData[e] !== 33) e++;   // '!'
      const name = ascii(mapData, p, e + 1); if (name === CHUNKMAP_SIG) break;
      chunks[name] = { offset: u64(mdv, e + 1), size: u64(mdv, e + 9) }; p = e + 17;
    }
    async function chunk(name) {
      const c = chunks[name]; if (!c) return null;
      const h = await bytes(file, c.offset, 16), dv = new DataView(h.buffer);
      if (dv.getUint32(0, true) !== MAGIC) throw new Error("damaged chunk " + name);
      return bytes(file, c.offset + 16 + dv.getUint32(4, true), u64(dv, 8));
    }
    async function meta(name, key) { const d = await chunk(name); if (!d) return null;
      if (d[0] === 60) throw new Error("XML metadata is not supported here"); const j = await lite(d); return j[key] || j; }

    const A = await meta("ImageAttributesLV!", "SLxImageAttributes");
    if (!A) throw new Error("no image attributes in the file");
    const comp = A.uiComp || 1, bits = A.uiBpcInMemory, w = A.uiWidth, h = A.uiHeight;
    const ecomp = A.eCompression === undefined ? 2 : A.eCompression;
    if (ecomp === 1) throw new Error("lossy-compressed .nd2 files are not supported here");
    if (![8, 16, 32].includes(bits)) throw new Error(bits + "-bit images are not supported");
    const E = await meta("ImageMetadataLV!", "SLxExperiment");
    const loops = E ? experiment(E) : [];
    let px = 0;
    try { const M = await meta("ImageMetadataSeqLV|0!", "SLxPictureMetadata"); px = (M && M.dCalibration) || 0; } catch (_) {}
    if (!px) { try { const C = await meta("ImageCalibrationLV|0!", "SLxCalibration"); px = (C && C.dCalibration) || 0; } catch (_) {} }
    const zl = loops.find((l) => l.type === 4);
    let dz = zl ? zl.step : 0; if (zl && !dz && zl.count > 1) dz = Math.abs(zl.high - zl.low) / (zl.count - 1);

    // planes: (t, z) of every frame with position, channel loop etc. at index 0
    const frames = Object.keys(chunks).filter((k) => k.startsWith("ImageDataSeq|")).length;
    const counts = loops.map((l) => l.count), total = counts.reduce((a, b) => a * b, 1);
    const planes = [];
    for (let s = 0; s < Math.min(total, Math.max(frames, 1)); s++) {
      let r = s; const idx = new Array(loops.length);
      for (let k = loops.length - 1; k >= 0; k--) { idx[k] = r % counts[k]; r = Math.floor(r / counts[k]); }
      let t = 0, z = 0, other = false;
      loops.forEach((l, k) => { const ax = LOOP_AXIS[l.type] || "U";
        if (ax === "T") t = idx[k]; else if (ax === "Z") z = idx[k]; else if (idx[k]) other = true; });
      if (!other && chunks[`ImageDataSeq|${s}!`]) planes.push({ seq: s, t, z });
    }
    const nT = Math.max(1, ...planes.map((q) => q.t + 1)), nZ = Math.max(1, ...planes.map((q) => q.z + 1));
    return { file, name: file.name, size: file.size, w, h, comp, bits, widthBytes: A.uiWidthBytes || w * comp * bits / 8,
      lossless: ecomp === 0, px, dz, loops: loops.map((l) => ({ axis: LOOP_AXIS[l.type] || "U", count: l.count })),
      nT, nZ, planes, chunk };
  }

  /* one plane (component `c`) as Float32Array of raw values */
  async function readPlane(info, seq, c = 0) {
    let d = await info.chunk(`ImageDataSeq|${seq}!`);
    if (!d) throw new Error("frame " + seq + " is missing");
    d = d.subarray(8);
    if (info.lossless) d = await inflate(d);
    const { w, h, comp, bits } = info, by = bits / 8, wb = info.widthBytes;
    if (d.length < (h - 1) * wb + w * comp * by) throw new Error("frame " + seq + " is incomplete");
    const dv = new DataView(d.buffer, d.byteOffset, d.byteLength), out = new Float32Array(w * h);
    for (let y = 0; y < h; y++) { let o = y * wb + c * by, i = y * w;
      if (bits === 16) for (let x = 0; x < w; x++, o += comp * 2) out[i + x] = dv.getUint16(o, true);
      else if (bits === 8) for (let x = 0; x < w; x++, o += comp) out[i + x] = d[o];
      else for (let x = 0; x < w; x++, o += comp * 4) out[i + x] = dv.getFloat32(o, true); }
    return out;
  }

  /* ---------- the flattened 8-bit image the desktop Fiber model page shows ----------
     flat = img / gaussian(img, sigma) (sigma = 2.5 µm by default), shown between its 1st and 99.7th percentile.
     The Gaussian is approximated by three box blurs; the strokes do not depend on it (the computer recomputes the
     exact image for training). */
  function boxes(sigma, n = 3) {
    const wIdeal = Math.sqrt(12 * sigma * sigma / n + 1); let wl = Math.floor(wIdeal); if (wl % 2 === 0) wl--;
    const m = Math.round((12 * sigma * sigma - n * wl * wl - 4 * n * wl - 3 * n) / (-4 * wl - 4));
    return Array.from({ length: n }, (_, i) => (i < m ? wl : wl + 2));
  }
  function boxPass(src, dst, w, h, r, horiz) {
    const n = horiz ? w : h, lines = horiz ? h : w, step = horiz ? 1 : w, inv = 1 / (2 * r + 1);
    const mirror = (i) => { while (i < 0 || i >= n) i = i < 0 ? -i - 1 : 2 * n - i - 1; return i; };
    for (let l = 0; l < lines; l++) {
      const base = horiz ? l * w : l; let acc = 0;
      for (let i = -r; i <= r; i++) acc += src[base + mirror(i) * step];
      for (let i = 0; i < n; i++) {
        dst[base + i * step] = acc * inv;
        acc += src[base + mirror(i + r + 1) * step] - src[base + mirror(i - r) * step];
      }
    }
  }
  function blur(img, w, h, sigma) {
    let a = Float32Array.from(img), b = new Float32Array(img.length);
    for (const s of boxes(sigma)) { const r = (s - 1) / 2; boxPass(a, b, w, h, r, true); boxPass(b, a, w, h, r, false); }
    return a;
  }
  function display(raw, w, h, px, sigmaUm = 2.5) {
    const sig = Math.max(1, sigmaUm / (px || 0.1));
    const bg = blur(raw, w, h, Math.min(sig, Math.min(w, h) / 3));
    const flat = new Float32Array(raw.length);
    for (let i = 0; i < raw.length; i++) flat[i] = raw[i] / (bg[i] + 1e-6);
    const step = Math.max(1, Math.floor(flat.length / 250000)), sample = [];
    for (let i = 0; i < flat.length; i += step) sample.push(flat[i]);
    sample.sort((x, y) => x - y);
    const lo = sample[Math.floor(.01 * (sample.length - 1))], hi = sample[Math.floor(.997 * (sample.length - 1))];
    const k = 255 / Math.max(hi - lo, 1e-9), gray = new Uint8Array(raw.length);
    for (let i = 0; i < flat.length; i++) { const v = (flat[i] - lo) * k; gray[i] = v < 0 ? 0 : v > 255 ? 255 : v; }
    return gray;
  }
  /* raw values at a 6 × 6 grid: lets the computer check that a plane is the same plane */
  function fingerprint(raw, w, h) {
    const out = [];
    for (let j = 0; j < 6; j++) for (let i = 0; i < 6; i++) out.push(raw[Math.floor((j + .5) * h / 6) * w + Math.floor((i + .5) * w / 6)]);
    return out;
  }

  global.ND2 = { open, readPlane, display, fingerprint, lite };
})(typeof window !== "undefined" ? window : globalThis);
