// The main readback in the 8-bit card formats (5 = UYVY BT.709, 6 = UYVY BT.601, limited range).
//
// Reads one real shared texture in every way the addon offers and compares the bytes with the CPU converter
// (convertBgraToCard) and, with a video layer below the page, with a target of the same size and format.
// Formats 1-3 are checked too, so the shared code paths stay as they were.
//
//   npx electron@<version> test/main-card-formats.js      Windows: again with FS_READBACK=d3d11
//
// Needs a real GPU, see probe.js. Ends with exit code 1 when something differs.

const { app, BrowserWindow } = require("electron")
const osr = require("..")

// colors, both gradients and see-through areas; the odd steps put different colors into one pixel pair
const PAGE = `<body style="margin:0;overflow:hidden;background:transparent"><canvas id="c"></canvas><script>
  const c = document.getElementById("c"), x = c.getContext("2d"); c.width = innerWidth; c.height = innerHeight; c.style.display = "block"
  for (let i = 0; i < c.width; i += 7) { x.fillStyle = "hsl(" + (i * 1.7) % 360 + ",100%," + (10 + (i * 3) % 80) + "%)"; x.fillRect(i, 0, 7, c.height / 2) }
  const g = x.createLinearGradient(0, 0, c.width, 0); g.addColorStop(0, "#000"); g.addColorStop(1, "#fff"); x.fillStyle = g; x.fillRect(0, c.height / 2, c.width, c.height / 4)
  for (let i = 0; i < c.width; i += 11) { x.fillStyle = "rgba(255,120,30," + (i % 100) / 100 + ")"; x.fillRect(i, c.height * 0.75, 11, c.height / 8) }
</script><i id="t" style="position:absolute;left:0;top:0;width:2px;height:2px"></i><script>let n = 0; setInterval(() => (document.getElementById("t").style.background = n++ % 2 ? "#fff" : "#000"), 50)</script></body>`

let failed = 0
function compare(name, got, want) {
    let worst = 0
    let count = 0
    if (got.length === want.length) {
        for (let i = 0; i < want.length; i++) {
            const d = Math.abs(got[i] - want[i])
            if (d) count++
            if (d > worst) worst = d
        }
    }
    const ok = got.length === want.length && worst === 0
    if (!ok) failed++
    console.log(`${ok ? "ok  " : "FAIL"} ${name}${ok ? "" : got.length !== want.length ? `: ${got.length} bytes instead of ${want.length}` : `: ${count} bytes differ, by up to ${worst}`}`)
}

async function check(source, w, h) {
    // the pooled buffers are reused, so each result is copied
    const once = async (f, sw = 0, sh = 0) => {
        let released = 0
        const r = await osr.readbackOnce(source, w, h, f, "once", sw, sh, () => released++)
        if (released !== 1) throw new Error("onRelease was called " + released + " times")
        return r
    }
    const twoPhase = async (f, targets, video) => {
        await osr.readbackConsume(source, w, h, f, "two", 0, 0, targets, video)
        return osr.readbackFinish("two", w, h, f, 0, 0, undefined, targets)
    }

    const bgra = Buffer.from(await osr.readback(source, w, h, 0))
    const cpu = { 1: osr.convertBgraToUyvy(bgra, w, h), 2: osr.convertBgraToUyva(bgra, w, h) }
    for (const f of [5, 6]) cpu[f] = osr.convertBgraToCard(bgra, w, h, f)
    const video = { width: 320, height: 180, format: 3, data: Buffer.from(Array.from({ length: 320 * 180 }, (_, i) => [i % 256, (i * 7) % 256, (i >> 8) % 256, 255]).flat()) }

    // 1 and 2 need a width that is a multiple of 4
    for (const f of w % 4 ? [5, 6] : [1, 2, 5, 6]) {
        const name = `${w}x${h} format ${f}`
        compare(`${name} readback`, await osr.readback(source, w, h, f), cpu[f])
        compare(`${name} readbackOnce`, await once(f), cpu[f])
        compare(`${name} consume + finish`, await twoPhase(f), cpu[f])
        const scaled = await once(f, 320, 180)
        compare(`${name} with a small picture beside it`, scaled.main, cpu[f])
        if (f < 5 || !osr.targetsSupported) continue
        const targets = [{ width: w, height: h, format: f }]
        const both = await twoPhase(f, targets)
        compare(`${name} with a target of the same kind`, both.main, both.targets[0])
        if (!osr.videoLayerSupported) continue
        const layered = await twoPhase(f, targets, video)
        compare(`${name} over a video layer`, layered.main, layered.targets[0])
        if (layered.main.equals(cpu[f])) {
            failed++
            console.log(`FAIL ${name}: the video layer does not show`)
        }
    }
}

function size(width, height) {
    return new Promise((resolve, reject) => {
        const win = new BrowserWindow({ width, height, show: false, enableLargerThanScreen: true, transparent: true, frame: false, webPreferences: { offscreen: { useSharedTexture: true } } })
        win.setContentSize(width, height)
        const timer = setTimeout(() => reject(new Error("no shared texture came")), 15000)
        let paints = 0
        let busy = false
        win.webContents.setFrameRate(30)
        win.webContents.on("paint", async (event) => {
            const tex = event.texture
            // the first paints may come before the canvas is drawn
            if (!tex || busy || ++paints < 10) return tex && tex.release()
            busy = true
            clearTimeout(timer)
            const info = tex.textureInfo
            // Electron moved the handle from `sharedTextureHandle` and `planes` into `handle`
            const handle = info.handle || {}
            const pixmap = handle.nativePixmap || info
            const source = process.platform === "linux" ? { planes: pixmap.planes, modifier: pixmap.modifier } : info.sharedTextureHandle || handle.ntHandle || handle.ioSurface
            try {
                await check(source, info.codedSize.width, info.codedSize.height)
                resolve()
            } catch (err) {
                reject(err)
            } finally {
                tex.release()
                win.destroy()
            }
        })
        win.loadURL("data:text/html;charset=utf-8," + encodeURIComponent(PAGE))
    })
}

app.on("window-all-closed", () => {})
app.whenReady().then(async () => {
    try {
        if (osr.mainCardFormats !== true) {
            failed++
            console.log("FAIL mainCardFormats is not announced")
        }
        for (const [w, h] of [[1920, 1080], [1280, 720], [720, 576], [854, 480]]) await size(w, h)
        console.log(`${failed ? failed + " FAILED" : "all ok"} (${process.platform}, ${osr._readbackBackend()})`)
    } catch (err) {
        failed++
        console.log("FAILED", err)
    }
    app.exit(failed ? 1 : 0)
})
