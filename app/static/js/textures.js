import * as THREE from "three";

function makeCanvas(w, h) {
  const canvas = document.createElement("canvas");
  canvas.width = w;
  canvas.height = h;
  return { canvas, ctx: canvas.getContext("2d") };
}

function toTexture(canvas, repeatX = 1, repeatY = 1, isColor = true) {
  const tex = new THREE.CanvasTexture(canvas);
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.repeat.set(repeatX, repeatY);
  if (isColor) tex.colorSpace = THREE.SRGBColorSpace;
  tex.needsUpdate = true;
  return tex;
}

export function createLimestoneTextures(repeatX = 2, repeatY = 2) {
  const { canvas: cCol, ctx: ctxCol } = makeCanvas(512, 512);
  const { canvas: cBump, ctx: ctxBump } = makeCanvas(512, 512);

  ctxCol.fillStyle = "#e8e0d2";
  ctxCol.fillRect(0, 0, 512, 512);
  ctxBump.fillStyle = "#c8c8c8";
  ctxBump.fillRect(0, 0, 512, 512);

  // Subtle mineral speckles
  for (let i = 0; i < 6500; i++) {
    const x = Math.random() * 512;
    const y = Math.random() * 512;
    const s = 1 + Math.random() * 2.2;
    const tone = 212 + Math.floor(Math.random() * 32);
    ctxCol.fillStyle = `rgb(${tone}, ${tone - 6}, ${tone - 15})`;
    ctxCol.fillRect(x, y, s, s);
    const b = 175 + Math.floor(Math.random() * 50);
    ctxBump.fillStyle = `rgb(${b},${b},${b})`;
    ctxBump.fillRect(x, y, s, s);
  }

  // Ashlar stone courses + vertical joints
  const rows = 4;
  const rowH = 512 / rows;
  ctxCol.strokeStyle = "rgba(130, 118, 102, 0.45)";
  ctxCol.lineWidth = 3;
  ctxBump.strokeStyle = "#454545";
  ctxBump.lineWidth = 4;

  for (let r = 0; r < rows; r++) {
    const y = r * rowH;
    ctxCol.beginPath();
    ctxCol.moveTo(0, y);
    ctxCol.lineTo(512, y);
    ctxCol.stroke();

    ctxBump.beginPath();
    ctxBump.moveTo(0, y);
    ctxBump.lineTo(512, y);
    ctxBump.stroke();

    const offset = (r % 2) * 128;
    for (let x = offset; x < 512; x += 256) {
      ctxCol.beginPath();
      ctxCol.moveTo(x, y);
      ctxCol.lineTo(x, y + rowH);
      ctxCol.stroke();

      ctxBump.beginPath();
      ctxBump.moveTo(x, y);
      ctxBump.lineTo(x, y + rowH);
      ctxBump.stroke();
    }
  }

  return {
    map: toTexture(cCol, repeatX, repeatY, true),
    bumpMap: toTexture(cBump, repeatX, repeatY, false),
  };
}

export function createWoodTextures(baseHex = "#8c5328", darkHex = "#5e3314") {
  const { canvas: cCol, ctx: ctxCol } = makeCanvas(512, 512);
  const { canvas: cBump, ctx: ctxBump } = makeCanvas(512, 512);

  ctxCol.fillStyle = baseHex;
  ctxCol.fillRect(0, 0, 512, 512);
  ctxBump.fillStyle = "#909090";
  ctxBump.fillRect(0, 0, 512, 512);

  // Longitudinal wood grain fibers
  for (let i = 0; i < 240; i++) {
    const x = Math.random() * 512;
    const w = 1 + Math.random() * 3;
    ctxCol.fillStyle = i % 3 === 0 ? darkHex : "rgba(210, 148, 86, 0.25)";
    ctxCol.globalAlpha = 0.2 + Math.random() * 0.35;
    ctxCol.fillRect(x, 0, w, 512);

    const b = 110 + Math.floor(Math.random() * 70);
    ctxBump.fillStyle = `rgb(${b},${b},${b})`;
    ctxBump.globalAlpha = 0.35;
    ctxBump.fillRect(x, 0, w, 512);
  }
  ctxCol.globalAlpha = 1;
  ctxBump.globalAlpha = 1;

  return {
    map: toTexture(cCol, 1, 1, true),
    bumpMap: toTexture(cBump, 1, 1, false),
  };
}

export function createMarbleTexture(repeatX = 3, repeatY = 3) {
  const { canvas, ctx } = makeCanvas(512, 512);
  ctx.fillStyle = "#f2ede3";
  ctx.fillRect(0, 0, 512, 512);

  // Organic Carrara veins
  for (let v = 0; v < 18; v++) {
    ctx.beginPath();
    let x = Math.random() * 512;
    let y = Math.random() * 512;
    ctx.moveTo(x, y);
    for (let s = 0; s < 14; s++) {
      x += 28 + (Math.random() - 0.3) * 24;
      y += 18 + (Math.random() - 0.5) * 30;
      ctx.lineTo(x, y);
    }
    ctx.strokeStyle = v % 4 === 0 ? "rgba(182, 160, 122, 0.28)" : "rgba(138, 136, 132, 0.22)";
    ctx.lineWidth = 1 + Math.random() * 2.8;
    ctx.stroke();
  }

  return toTexture(canvas, repeatX, repeatY, true);
}

export function createSlatePaverTextures(repeatX = 12, repeatY = 12) {
  const { canvas: cCol, ctx: ctxCol } = makeCanvas(512, 512);
  const { canvas: cBump, ctx: ctxBump } = makeCanvas(512, 512);

  ctxCol.fillStyle = "#7e8690";
  ctxCol.fillRect(0, 0, 512, 512);
  ctxBump.fillStyle = "#b8b8b8";
  ctxBump.fillRect(0, 0, 512, 512);

  const cols = 4;
  const rows = 4;
  const cw = 512 / cols;
  const ch = 512 / rows;

  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      const shade = 115 + Math.floor(Math.random() * 24);
      ctxCol.fillStyle = `rgb(${shade}, ${shade + 5}, ${shade + 11})`;
      ctxCol.fillRect(c * cw + 3, r * ch + 3, cw - 6, ch - 6);
    }
  }

  // Grit speckle
  for (let i = 0; i < 4000; i++) {
    const x = Math.random() * 512;
    const y = Math.random() * 512;
    ctxCol.fillStyle = "rgba(45, 50, 58, 0.16)";
    ctxCol.fillRect(x, y, 2, 2);
  }

  return {
    map: toTexture(cCol, repeatX, repeatY, true),
    bumpMap: toTexture(cBump, repeatX, repeatY, false),
  };
}

export function createSkyDomeTexture() {
  const { canvas, ctx } = makeCanvas(1024, 512);
  const grad = ctx.createLinearGradient(0, 0, 0, 512);
  grad.addColorStop(0.0, "#6ba5df");
  grad.addColorStop(0.45, "#a9cde9");
  grad.addColorStop(0.75, "#e2edf7");
  grad.addColorStop(1.0, "#edf2f7");
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, 1024, 512);

  // Soft daylight clouds
  ctx.fillStyle = "rgba(255, 255, 255, 0.35)";
  for (let i = 0; i < 24; i++) {
    const cx = Math.random() * 1024;
    const cy = 110 + Math.random() * 170;
    const rx = 50 + Math.random() * 110;
    const ry = 14 + Math.random() * 26;
    ctx.beginPath();
    ctx.ellipse(cx, cy, rx, ry, 0, 0, Math.PI * 2);
    ctx.fill();
  }

  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

export function createNightSkyTexture() {
  const { canvas, ctx } = makeCanvas(1024, 512);
  const grad = ctx.createLinearGradient(0, 0, 0, 512);
  grad.addColorStop(0.0, "#050914");
  grad.addColorStop(0.55, "#0d172c");
  grad.addColorStop(0.85, "#192844");
  grad.addColorStop(1.0, "#243554");
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, 1024, 512);

  for (let i = 0; i < 240; i++) {
    const x = Math.random() * 1024;
    const y = Math.random() * 340;
    const r = 0.5 + Math.random() * 1.4;
    ctx.fillStyle = `rgba(255, 250, 235, ${0.35 + Math.random() * 0.65})`;
    ctx.beginPath();
    ctx.arc(x, y, r, 0, Math.PI * 2);
    ctx.fill();
  }

  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

export function createLitWindowTexture(warmHex = "#ffcf7a") {
  const { canvas, ctx } = makeCanvas(256, 320);
  const grad = ctx.createLinearGradient(0, 0, 0, 320);
  grad.addColorStop(0.0, "#fff2cf");
  grad.addColorStop(0.45, warmHex);
  grad.addColorStop(1.0, "#9e6624");
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, 256, 320);

  // Subtle interior curtains on left & right
  ctx.fillStyle = "rgba(35, 22, 14, 0.36)";
  ctx.fillRect(0, 0, 34, 320);
  ctx.fillRect(222, 0, 34, 320);

  // Window muntin crossbars
  ctx.fillStyle = "rgba(24, 28, 34, 0.85)";
  ctx.fillRect(123, 0, 10, 320);
  ctx.fillRect(0, 155, 256, 10);

  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

export function createNametagTexture(nameText = "Mandy") {
  const { canvas, ctx } = makeCanvas(256, 96);
  ctx.fillStyle = "#d8b26e";
  ctx.fillRect(0, 0, 256, 96);
  ctx.strokeStyle = "#5c4218";
  ctx.lineWidth = 8;
  ctx.strokeRect(4, 4, 248, 88);
  ctx.fillStyle = "#1a140c";
  ctx.font = "bold 46px Georgia, serif";
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.fillText(nameText, 128, 50);

  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}
