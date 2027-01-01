// All geometry uses the original camera coordinate system. No stretching on resize.
const canvas = document.getElementById("screen");
const ctx = canvas.getContext("2d");
const w = 960,
  h = 540;
let renderId = 0,
  lastImage = null;
const rect = (x, y, width, height, c) => {
  ctx.fillStyle = c;
  ctx.fillRect(x, y, width, height);
};
function path(coords, color, fill = false, width = 1) {
  ctx.beginPath();
  for (let i = 0; i < coords.length; i += 2) ctx.lineTo(coords[i], coords[i + 1]);
  if (fill) {
    ctx.closePath();
    ctx.fillStyle = color;
    ctx.fill();
  } else {
    ctx.strokeStyle = color;
    ctx.lineWidth = width;
    ctx.stroke();
  }
}
function circle(x, y, r, color) {
  ctx.beginPath();
  ctx.arc(x, y, r, 0, 2 * Math.PI);
  ctx.fillStyle = color;
  ctx.fill();
}
function grid() {
  rect(0, 0, w, h, "#0b202b");
  for (let i = 0; i <= w; i += 48) rect(i, 0, 1, h, "#203945");
  for (let i = 0; i <= h; i += 48) rect(0, i, w, 1, "#203945");
  for (const [x, y, sx, sy] of [
    [32, 30, 1, 1],
    [928, 30, -1, 1],
    [32, 510, 1, -1],
    [928, 510, -1, -1],
  ])
    path([x + 30 * sx, y, x, y, x, y + 30 * sy], "#4c727d", false, 3);
}
function crate(x, y, n) {
  rect(x, y, n, n, "#47616c");
  rect(x + 4, y + 4, n - 8, n - 8, "#324c57");
  path([x + 4, y + 4, x + n - 4, y + n - 4], "#486570", false, 5);
  rect(x + 6, y + 9, 18, 9, "#809598");
  rect(x, y + n - 6, n, 6, "#293f4d");
}
function bay() {
  rect(0, 0, w, h, "#132d3a");
  rect(0, 50, w, 242, "#233f4d");
  for (let x = 0; x < w; x += 24) rect(x, 60, 1, 225, "#30505d");
  for (let x = -20; x < w; x += 245) {
    rect(x, 48, 230, 50, "#33586a");
    for (let m = 0; m < 7; m++) rect(x + 4 + m * 32, 54, 28, 40, "#4f7c87");
    rect(x - 4, 24, 14, 280, "#112d3a");
    rect(x - 4, 246, 14, 58, "#b69057");
  }
  for (const y of [32, 43, 104]) rect(0, y, w, 6, "#17313f");
  for (const x of [105, 375, 634, 844]) {
    rect(x, 0, 2, 48, "#466270");
    rect(x - 42, 48, 86, 4, "#b0d5d2");
  }
  rect(298, 126, 364, 170, "#152d3b");
  rect(311, 136, 338, 155, "#294655");
  for (let y = 144; y < 290; y += 12) rect(311, y, 338, 2, "#1c3947");
  rect(349, 119, 262, 5, "#45606c");
  rect(0, 292, w, h - 292, "#25424d");
  for (let i = -20; i < 23; i++) path([480 + i * 35, 292, 480 + i * 169, h], "#314e58");
  for (let y = 300; y <= h; y += (y - 276) * 0.4) rect(0, y, w, 1, "#36515b");
  for (const x of [0, 1]) {
    ctx.save();
    if (x) {
      ctx.translate(w, 0);
      ctx.scale(-1, 1);
    }
    path([0, 453, 245, 296, 251, 296, 0, 466], "#8e8962", true);
    for (const [a, b, n] of [
      [-10, 248, 101],
      [93, 269, 80],
      [27, 174, 74],
      [162, 243, 60],
    ])
      crate(a, b, n);
    ctx.restore();
  }
  rect(0, 0, w, h, "#061a2933");
}
function figure(track) {
  const [l, t, r, b] = track.box;
  ctx.save();
  ctx.translate((l + r) / 2, t);
  ctx.scale((r - l) / 106, (b - t) / 208);
  ctx.beginPath();
  ctx.ellipse(0, 205, 54, 6, 0, 0, Math.PI * 2);
  ctx.fillStyle = "#09192477";
  ctx.fill();
  for (const side of [-1, 1]) {
    ctx.save();
    ctx.scale(side, 1);
    path([0, 104, 30, 104, 24, 191, 6, 193, -2, 136], "#0d2433", true);
    rect(5, 185, 21, 5, "#567581");
    rect(6, 195, 28, 10, "#091e28");
    ctx.restore();
  }
  rect(-11, 35, 22, 25, "#bd896b");
  circle(0, 26, 19, "#d7a887");
  circle(-18, 27, 4, "#d7a887");
  circle(18, 27, 4, "#d7a887");
  path([-19, 26, -22, 14, -11, 5, 7, 4, 18, 10, 20, 22, 16, 23, 9, 14, -12, 17], "#112635", true);
  const hat = track.helmet === "present";
  if (hat) {
    ctx.fillStyle = "#edbb51";
    ctx.beginPath();
    ctx.arc(0, 20, 21, Math.PI, 0);
    ctx.fill();
    rect(-25, 18, 50, 5, "#ffdc80");
    rect(-3, 0, 6, 18, "#ffdc80");
  }
  for (const s of [-1, 1]) {
    ctx.save();
    ctx.scale(s, 1);
    path([22, 50, 35, 56, 47, 116, 34, 120, 15, 81], "#3b6477", true);
    circle(41, 122, 7, "#d7a887");
    ctx.restore();
  }
  path([-11, 47, -32, 53, -27, 129, 27, 129, 32, 53, 11, 47, 0, 57], "#416a7d", true);
  if (track.vest === "present") {
    path([-10, 46, -29, 53, -25, 123, 25, 123, 29, 53, 10, 46, 0, 80], "#dea040", true);
    for (const x of [-20, 13]) rect(x, 51, 7, 50, "#f8e5a3");
    rect(-26, 96, 52, 9, "#fff3bd");
    rect(-1, 76, 2, 48, "#855733");
  }
  ctx.restore();
}
function annotate(s) {
  const [l, t, r, b] = s.zone;
  ctx.save();
  const k = s.width / 960;
  rect(l, t, r - l, b - t, "#ffba341a");
  ctx.strokeStyle = "#f4b953";
  ctx.lineWidth = 2 * k;
  ctx.strokeRect(l, t, r - l, b - t);
  ctx.setLineDash([10 * k, 8 * k]);
  path([s.line, 0, s.line, s.height], "#6fbcff", false, 2 * k);
  ctx.setLineDash([]);
  if (s.source === "demo") s.tracks.forEach(figure);
  for (const p of s.tracks) {
    const [x, y, right, bottom] = p.box;
    const c = p.alerted ? "#ffb55c" : "#58edbd";
    ctx.lineWidth = 2.7 * k;
    ctx.strokeStyle = c;
    ctx.strokeRect(x, y, right - x, bottom - y);
    circle((x + right) / 2, (y + bottom) / 2, 4.3 * k, c);
    const label = "#" + p.id + (p.dwell !== null ? "  " + p.dwell.toFixed(1) + " s" : "");
    ctx.font = "bold " + 18 * k + "px Consolas,monospace";
    const tw = ctx.measureText(label).width + 16 * k,
      top = y >= 28 * k ? y - 27 * k : y;
    const left = Math.max(0, Math.min(x, s.width - tw));
    rect(left, top, tw, 27 * k, c);
    ctx.fillStyle = "#102a32";
    ctx.fillText(label, left + 8 * k, top + 20 * k);
  }
  ctx.restore();
}

export function renderScene(state, visible) {
  const id = ++renderId;
  if (!visible) {
    lastImage = null;
    grid();
    return;
  }
  function paint(image) {
    if (id !== renderId) return;
    const scale = Math.min(w / state.width, h / state.height);
    if (state.source === "demo") bay();
    else if (!image) grid();
    else rect(0, 0, w, h, "#091a25");
    ctx.save();
    ctx.translate((w - state.width * scale) / 2, (h - state.height * scale) / 2);
    ctx.scale(scale, scale);
    if (image) ctx.drawImage(image, 0, 0, state.width, state.height);
    annotate(image && state.overlay ? { ...state, tracks: state.overlay } : state);
    ctx.restore();
  }
  if (state.source === "camera" && state.preview && state.jpeg) {
    const img = new Image();
    img.onload = () => {
      if (id === renderId) {
        lastImage = img;
        paint(img);
      }
    };
    img.onerror = () => {
      lastImage = null;
      paint(null);
    };
    img.src = "data:image/jpeg;base64," + state.jpeg;
  } else paint(state.preview ? lastImage : null);
}
