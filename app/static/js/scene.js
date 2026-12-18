import * as THREE from "three";
import {
  createLimestoneTextures,
  createLitWindowTexture,
  createMarbleTexture,
  createNametagTexture,
  createNightSkyTexture,
  createSlatePaverTextures,
  createWoodTextures,
} from "./textures.js";

const canvas = document.getElementById("hotel-canvas");
const exteriorHud = document.getElementById("exterior-hud");
const deskHud = document.getElementById("desk-hud");
const hoverTooltip = document.getElementById("hover-tooltip");

const renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.setSize(window.innerWidth, window.innerHeight);
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.12;

const scene = new THREE.Scene();
const skyTex = createNightSkyTexture();
scene.background = skyTex;
scene.fog = new THREE.FogExp2(0x0b1222, 0.011);

// Environment reflection map from the night sky dome
const pmrem = new THREE.PMREMGenerator(renderer);
const envScene = new THREE.Scene();
envScene.add(
  new THREE.Mesh(
    new THREE.SphereGeometry(20, 24, 16),
    new THREE.MeshBasicMaterial({ map: skyTex, side: THREE.BackSide })
  )
);
scene.environment = pmrem.fromScene(envScene, 0.04).texture;
pmrem.dispose();

const camera = new THREE.PerspectiveCamera(46, window.innerWidth / window.innerHeight, 0.1, 220);

const LOBBY_Y = 0.8;

const POSES = {
  exterior: { pos: new THREE.Vector3(0, 4.4, 29.5), look: new THREE.Vector3(0, 7.2, 1.5) },
  doorway: { pos: new THREE.Vector3(0, LOBBY_Y + 1.85, 4.4), look: new THREE.Vector3(0, LOBBY_Y + 1.7, -6.0) },
  desk: { pos: new THREE.Vector3(0, LOBBY_Y + 3.35, -3.55), look: new THREE.Vector3(0, LOBBY_Y + 1.55, -6.8) },
};

camera.position.copy(POSES.exterior.pos);
const currentLook = POSES.exterior.look.clone();
camera.lookAt(currentLook);

// Nighttime Moonlight & Ambient Bounce
const hemiLight = new THREE.HemisphereLight(0x466396, 0x161922, 0.72);
scene.add(hemiLight);

const moonLight = new THREE.DirectionalLight(0xaec8f5, 0.95);
moonLight.position.set(22, 32, 26);
moonLight.castShadow = true;
moonLight.shadow.mapSize.set(2048, 2048);
moonLight.shadow.bias = -0.0005;
moonLight.shadow.camera.left = -28;
moonLight.shadow.camera.right = 28;
moonLight.shadow.camera.top = 28;
moonLight.shadow.camera.bottom = -12;
scene.add(moonLight);

// Warm Hotel Facade & Entrance Spill Lights (with shadows)
const entranceGlow = new THREE.PointLight(0xffbe6b, 4.2, 16, 1.4);
entranceGlow.position.set(0, 5.2, 4.3);
entranceGlow.castShadow = true;
scene.add(entranceGlow);

for (const side of [-1, 1]) {
  const wingWarmWash = new THREE.PointLight(0xffb964, 2.4, 15, 1.5);
  wingWarmWash.position.set(side * 6.0, 9.5, 6.2);
  scene.add(wingWarmWash);
}

// Warm Interior Lobby Lighting
const lobbyWarmLight = new THREE.PointLight(0xffcf88, 4.4, 22, 1.3);
lobbyWarmLight.position.set(0, LOBBY_Y + 4.4, -5.2);
lobbyWarmLight.castShadow = true;
scene.add(lobbyWarmLight);

const vestibuleLight = new THREE.PointLight(0xffd28a, 2.8, 9, 1.4);
vestibuleLight.position.set(0, LOBBY_Y + 3.4, 1.6);
scene.add(vestibuleLight);

const deskLampLight = new THREE.SpotLight(0xffe4b8, 3.8, 12, Math.PI / 3.5, 0.45, 1.1);
deskLampLight.position.set(-1.3, LOBBY_Y + 3.4, -5.3);
deskLampLight.target.position.set(0, LOBBY_Y + 1.6, -7.2);
scene.add(deskLampLight);
scene.add(deskLampLight.target);

function makeLabelTexture(title, subtitle, accentHex) {
  const c = document.createElement("canvas");
  c.width = 512;
  c.height = 640;
  const ctx = c.getContext("2d");

  ctx.fillStyle = "#efe3cb";
  ctx.fillRect(0, 0, c.width, c.height);

  ctx.fillStyle = accentHex;
  ctx.fillRect(0, 0, c.width, 78);

  ctx.strokeStyle = "#b8a88b";
  ctx.lineWidth = 6;
  ctx.strokeRect(18, 18, c.width - 36, c.height - 36);

  ctx.fillStyle = "#ffffff";
  ctx.font = "bold 24px Segoe UI, sans-serif";
  ctx.fillText("CITY HOTEL H2 DOSSIER", 36, 48);

  ctx.fillStyle = "#221e19";
  ctx.font = "bold 46px Segoe UI, sans-serif";
  ctx.fillText(title, 36, 220);

  ctx.fillStyle = "#5c5347";
  ctx.font = "26px Segoe UI, sans-serif";
  ctx.fillText(subtitle, 36, 270);

  ctx.fillStyle = accentHex;
  ctx.fillRect(36, 310, 140, 6);

  ctx.fillStyle = "#7a6f61";
  ctx.font = "22px Segoe UI, sans-serif";
  ctx.fillText("Click to lift & inspect", 36, 560);

  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

function makePlaqueTexture(text) {
  const c = document.createElement("canvas");
  c.width = 1024;
  c.height = 160;
  const ctx = c.getContext("2d");
  ctx.fillStyle = "#18130d";
  ctx.fillRect(0, 0, c.width, c.height);
  ctx.strokeStyle = "#d8b26e";
  ctx.lineWidth = 8;
  ctx.strokeRect(8, 8, c.width - 16, c.height - 16);
  ctx.fillStyle = "#ffe19e";
  ctx.font = "bold 60px Georgia, serif";
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.fillText(text, c.width / 2, c.height / 2);
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

// PBR Materials
const stonePierTex = createLimestoneTextures(2, 4);
const stoneTrimTex = createLimestoneTextures(1, 1);
const woodOakTex = createWoodTextures("#9c6234", "#683c19");
const woodWalnutTex = createWoodTextures("#4f311f", "#2f1b10");
const marbleTex = createMarbleTexture(4, 4);
const marbleCounterTex = createMarbleTexture(2, 1);
const slateTex = createSlatePaverTextures(22, 10);

const litWinWarmTex = createLitWindowTexture("#ffcf7a");
const litWinSoftTex = createLitWindowTexture("#ffdca0");

const limestoneMat = new THREE.MeshStandardMaterial({
  map: stonePierTex.map,
  bumpMap: stonePierTex.bumpMap,
  bumpScale: 0.04,
  roughness: 0.82,
});
const limestoneTrimMat = new THREE.MeshStandardMaterial({
  map: stoneTrimTex.map,
  bumpMap: stoneTrimTex.bumpMap,
  bumpScale: 0.03,
  color: 0xe6dfd2,
  roughness: 0.74,
});
const stepStoneMat = new THREE.MeshStandardMaterial({
  map: stoneTrimTex.map,
  bumpMap: stoneTrimTex.bumpMap,
  bumpScale: 0.025,
  color: 0xd9d2c4,
  roughness: 0.76,
});
const sidewalkMat = new THREE.MeshStandardMaterial({
  map: slateTex.map,
  bumpMap: slateTex.bumpMap,
  bumpScale: 0.035,
  roughness: 0.82,
});
const roadMat = new THREE.MeshStandardMaterial({ color: 0x22262e, roughness: 0.88 });
const laneMat = new THREE.MeshBasicMaterial({ color: 0xcbc7bc });
const grassMat = new THREE.MeshStandardMaterial({ color: 0x2a4a24, roughness: 0.92 });
const ironMat = new THREE.MeshStandardMaterial({ color: 0x1b1e22, roughness: 0.38, metalness: 0.82 });
const woodMat = new THREE.MeshStandardMaterial({
  map: woodOakTex.map,
  bumpMap: woodOakTex.bumpMap,
  bumpScale: 0.02,
  roughness: 0.42,
  metalness: 0.04,
});
const woodDarkMat = new THREE.MeshStandardMaterial({ map: woodOakTex.map, color: 0x9b704e, roughness: 0.48 });
const walnutMat = new THREE.MeshStandardMaterial({
  map: woodWalnutTex.map,
  bumpMap: woodWalnutTex.bumpMap,
  bumpScale: 0.02,
  roughness: 0.44,
});
const marbleFloorMat = new THREE.MeshStandardMaterial({
  map: marbleTex,
  roughness: 0.18,
  metalness: 0.08,
  envMapIntensity: 0.9,
});
const marbleTopMat = new THREE.MeshStandardMaterial({
  map: marbleCounterTex,
  roughness: 0.16,
  metalness: 0.08,
  envMapIntensity: 1.0,
});
const brassMat = new THREE.MeshStandardMaterial({
  color: 0xd8b26e,
  roughness: 0.22,
  metalness: 0.9,
  envMapIntensity: 1.2,
});
const foliageMat = new THREE.MeshStandardMaterial({ color: 0x214223, roughness: 0.85 });
const treeFoliageMat = new THREE.MeshStandardMaterial({ color: 0x254726, roughness: 0.88 });
const planterMat = new THREE.MeshStandardMaterial({ color: 0x25292e, roughness: 0.65 });

const litWinMatA = new THREE.MeshStandardMaterial({
  map: litWinWarmTex,
  emissive: 0xffc76e,
  emissiveMap: litWinWarmTex,
  emissiveIntensity: 1.25,
  roughness: 0.25,
});
const litWinMatB = new THREE.MeshStandardMaterial({
  map: litWinSoftTex,
  emissive: 0xffd794,
  emissiveMap: litWinSoftTex,
  emissiveIntensity: 0.95,
  roughness: 0.25,
});
const darkWinMat = new THREE.MeshPhysicalMaterial({
  color: 0x162230,
  roughness: 0.1,
  metalness: 0.3,
  reflectivity: 0.9,
});

// ================= CITY GROUND, GRASS, SIDEWALK & ROAD =================
const groundPlane = new THREE.Mesh(new THREE.PlaneGeometry(240, 240), grassMat);
groundPlane.rotation.x = -Math.PI / 2;
groundPlane.position.y = -0.02;
groundPlane.receiveShadow = true;
scene.add(groundPlane);

const sidewalk = new THREE.Mesh(new THREE.BoxGeometry(84, 0.08, 12), sidewalkMat);
sidewalk.position.set(0, 0.0, 8.0);
sidewalk.receiveShadow = true;
scene.add(sidewalk);

for (const side of [-1, 1]) {
  const lawn = new THREE.Mesh(new THREE.BoxGeometry(36, 0.12, 3.0), grassMat);
  lawn.position.set(side * 21.8, 0.04, 13.7);
  lawn.receiveShadow = true;
  scene.add(lawn);
}

const walkway = new THREE.Mesh(new THREE.BoxGeometry(7.6, 0.09, 3.4), stepStoneMat);
walkway.position.set(0, 0.01, 13.7);
walkway.receiveShadow = true;
scene.add(walkway);

const road = new THREE.Mesh(new THREE.PlaneGeometry(220, 10.0), roadMat);
road.rotation.x = -Math.PI / 2;
road.position.set(0, 0.01, 20.2);
road.receiveShadow = true;
scene.add(road);

for (const zCurb of [15.25, 25.15]) {
  const curb = new THREE.Mesh(new THREE.BoxGeometry(220, 0.14, 0.28), stepStoneMat);
  curb.position.set(0, 0.05, zCurb);
  curb.receiveShadow = true;
  scene.add(curb);
}
for (let lx = -90; lx <= 90; lx += 7.5) {
  const dash = new THREE.Mesh(new THREE.PlaneGeometry(3.6, 0.22), laneMat);
  dash.rotation.x = -Math.PI / 2;
  dash.position.set(lx, 0.02, 20.2);
  scene.add(dash);
}

const farSidewalk = new THREE.Mesh(new THREE.BoxGeometry(220, 0.08, 9), sidewalkMat);
farSidewalk.position.set(0, 0.0, 29.7);
farSidewalk.receiveShadow = true;
scene.add(farSidewalk);

function addStreetTree(xPos, zPos) {
  const g = new THREE.Group();
  const trunk = new THREE.Mesh(new THREE.CylinderGeometry(0.16, 0.24, 2.8, 10), woodDarkMat);
  trunk.position.set(xPos, 1.4, zPos);
  trunk.castShadow = true;
  g.add(trunk);

  const canopy1 = new THREE.Mesh(new THREE.SphereGeometry(1.45, 14, 12), treeFoliageMat);
  canopy1.position.set(xPos, 3.4, zPos);
  canopy1.castShadow = true;
  g.add(canopy1);

  const canopy2 = new THREE.Mesh(new THREE.SphereGeometry(1.05, 12, 10), treeFoliageMat);
  canopy2.position.set(xPos + 0.65, 3.0, zPos + 0.35);
  canopy2.castShadow = true;
  g.add(canopy2);

  scene.add(g);
}

function addStreetLamp(xPos, zPos, castLight = false) {
  const g = new THREE.Group();
  const pole = new THREE.Mesh(new THREE.CylinderGeometry(0.06, 0.1, 4.8, 10), ironMat);
  pole.position.set(xPos, 2.4, zPos);
  pole.castShadow = true;
  g.add(pole);

  const arm = new THREE.Mesh(new THREE.BoxGeometry(0.8, 0.08, 0.08), ironMat);
  arm.position.set(xPos, 4.75, zPos + 0.3);
  arm.rotation.y = Math.PI / 2;
  g.add(arm);

  const globe = new THREE.Mesh(
    new THREE.SphereGeometry(0.22, 12, 10),
    new THREE.MeshStandardMaterial({ color: 0xffe8b0, emissive: 0xffc864, emissiveIntensity: 1.6 })
  );
  globe.position.set(xPos, 4.55, zPos + 0.65);
  g.add(globe);

  if (castLight) {
    const lampLight = new THREE.PointLight(0xffcb78, 3.2, 14, 1.5);
    lampLight.position.set(xPos, 4.3, zPos + 0.65);
    lampLight.castShadow = true;
    g.add(lampLight);
  }
  scene.add(g);
}

for (const x of [-14, -7.5, 7.5, 14, -22, 22]) {
  addStreetTree(x, 13.7);
}
addStreetLamp(-5.2, 14.5, true);
addStreetLamp(5.2, 14.5, true);
addStreetLamp(-17.5, 14.5, false);
addStreetLamp(17.5, 14.5, false);

// Surrounding City Buildings with realistic lit & dark night windows
function addCityBuilding(x, z, w, h, d, wallColor) {
  const bGroup = new THREE.Group();
  const body = new THREE.Mesh(
    new THREE.BoxGeometry(w, h, d),
    new THREE.MeshStandardMaterial({ color: wallColor, roughness: 0.85 })
  );
  body.position.set(x, h / 2, z);
  body.castShadow = true;
  body.receiveShadow = true;
  bGroup.add(body);

  const floors = Math.floor(h / 3.2);
  const cols = Math.max(2, Math.floor(w / 2.6));
  for (let f = 1; f < floors; f++) {
    for (let c = 0; c < cols; c++) {
      const wx = x - w / 2 + 1.3 + c * ((w - 2.6) / Math.max(1, cols - 1));
      const seed = Math.abs(Math.sin(wx * 12.9898 + f * 78.233)) % 1;
      const mat = seed > 0.68 ? darkWinMat : seed > 0.34 ? litWinMatA : litWinMatB;
      const win = new THREE.Mesh(new THREE.PlaneGeometry(1.1, 1.5), mat);
      win.position.set(wx, 1.8 + f * 3.1, z + d / 2 + 0.03);
      bGroup.add(win);
    }
  }
  scene.add(bGroup);
}

addCityBuilding(-16.5, -1.5, 10.5, 16, 11, 0x5c4239);
addCityBuilding(-28.5, -0.5, 11.5, 24, 12, 0x4b525c);
addCityBuilding(16.5, -1.5, 10.5, 18, 11, 0x6b6054);
addCityBuilding(28.5, -0.5, 11.5, 26, 12, 0x454e59);

addCityBuilding(-36, -24, 14, 34, 12, 0x3a4352);
addCityBuilding(-20, -28, 12, 42, 12, 0x2e3644);
addCityBuilding(20, -28, 13, 38, 12, 0x353e4c);
addCityBuilding(36, -24, 14, 32, 12, 0x424a56);

// ================= TALL GRAND CITY HOTEL (5 STORIES) =================
const stepDepth = 0.68;
for (let i = 0; i < 4; i++) {
  const h = (i + 1) * 0.2;
  const step = new THREE.Mesh(new THREE.BoxGeometry(6.8, h, stepDepth), stepStoneMat);
  step.position.set(0, h / 2, 6.2 - i * stepDepth);
  step.castShadow = true;
  step.receiveShadow = true;
  scene.add(step);
}
const landing = new THREE.Mesh(new THREE.BoxGeometry(6.8, LOBBY_Y, 1.5), stepStoneMat);
landing.position.set(0, LOBBY_Y / 2, 3.15);
landing.receiveShadow = true;
scene.add(landing);

function addStairRailing(xPos) {
  const railGroup = new THREE.Group();
  const zStart = 6.35;
  const zEnd = 3.85;
  const yStart = 0.92;
  const yEnd = LOBBY_Y + 0.92;
  const dy = yEnd - yStart;
  const dz = zEnd - zStart;
  const len = Math.hypot(dy, dz);

  const topBar = new THREE.Mesh(new THREE.BoxGeometry(0.06, 0.05, len), ironMat);
  topBar.position.set(xPos, (yStart + yEnd) / 2, (zStart + zEnd) / 2);
  topBar.rotation.x = Math.atan2(dy, -dz);
  topBar.castShadow = true;
  railGroup.add(topBar);

  const midBar = new THREE.Mesh(new THREE.BoxGeometry(0.035, 0.03, len), ironMat);
  midBar.position.set(xPos, (yStart + yEnd) / 2 - 0.68, (zStart + zEnd) / 2);
  midBar.rotation.x = Math.atan2(dy, -dz);
  railGroup.add(midBar);

  for (let p = 0; p <= 6; p++) {
    const t = p / 6;
    const pz = zStart + dz * t;
    const stepTop = Math.min(LOBBY_Y, 0.2 + Math.floor(t * 4) * 0.2);
    const postTop = yStart + dy * t;
    const postH = postTop - stepTop + 0.2;
    const post = new THREE.Mesh(new THREE.BoxGeometry(0.04, postH, 0.04), ironMat);
    post.position.set(xPos, stepTop + postH / 2 - 0.1, pz);
    post.castShadow = true;
    railGroup.add(post);
  }
  scene.add(railGroup);
}

addStairRailing(-2.45);
addStairRailing(0.0);
addStairRailing(2.45);

function addTopiary(xPos, zPos) {
  const g = new THREE.Group();
  const pot = new THREE.Mesh(new THREE.BoxGeometry(0.75, 0.65, 0.75), planterMat);
  pot.position.set(xPos, LOBBY_Y + 0.32, zPos);
  pot.castShadow = true;
  g.add(pot);

  const bushLow = new THREE.Mesh(new THREE.SphereGeometry(0.45, 16, 12), foliageMat);
  bushLow.position.set(xPos, LOBBY_Y + 0.72, zPos);
  bushLow.castShadow = true;
  g.add(bushLow);

  const trunk = new THREE.Mesh(new THREE.CylinderGeometry(0.04, 0.05, 0.9, 10), woodDarkMat);
  trunk.position.set(xPos, LOBBY_Y + 1.15, zPos);
  g.add(trunk);

  const crown = new THREE.Mesh(new THREE.SphereGeometry(0.46, 18, 14), foliageMat);
  crown.position.set(xPos, LOBBY_Y + 1.68, zPos);
  crown.castShadow = true;
  g.add(crown);

  scene.add(g);
}

addTopiary(-3.05, 4.1);
addTopiary(3.05, 4.1);

// Tall Hotel Left & Right Wings with Realistic Glowing Windows
for (const side of [-1, 1]) {
  const pier = new THREE.Mesh(new THREE.BoxGeometry(7.2, 21.5, 6.0), limestoneMat);
  pier.position.set(side * 5.45, 10.75, 0.6);
  pier.castShadow = true;
  pier.receiveShadow = true;
  scene.add(pier);

  for (let row = 0; row < 21; row++) {
    const block = new THREE.Mesh(new THREE.BoxGeometry(1.5, 0.84, 0.22), limestoneTrimMat);
    block.position.set(side * 2.65, 0.5 + row * 0.96, 3.62);
    block.castShadow = true;
    block.receiveShadow = true;
    scene.add(block);
  }

  for (let floor = 0; floor < 4; floor++) {
    for (let col = 0; col < 2; col++) {
      const wx = side * (4.8 + col * 2.4);
      const wy = 4.2 + floor * 4.1;
      const isDark = floor === 2 && col === 1 && side === -1;
      const wMat = isDark ? darkWinMat : (floor + col) % 2 === 0 ? litWinMatA : litWinMatB;
      const wPane = new THREE.Mesh(new THREE.BoxGeometry(1.35, 2.2, 0.12), wMat);
      wPane.position.set(wx, wy, 3.58);
      scene.add(wPane);

      const sill = new THREE.Mesh(new THREE.BoxGeometry(1.6, 0.16, 0.24), limestoneTrimMat);
      sill.position.set(wx, wy - 1.16, 3.65);
      sill.receiveShadow = true;
      scene.add(sill);

      const header = new THREE.Mesh(new THREE.BoxGeometry(1.6, 0.22, 0.24), limestoneTrimMat);
      header.position.set(wx, wy + 1.18, 3.65);
      header.castShadow = true;
      scene.add(header);
    }
  }
}

const topRoofCornice = new THREE.Mesh(new THREE.BoxGeometry(18.8, 0.65, 6.8), limestoneTrimMat);
topRoofCornice.position.set(0, 21.6, 0.6);
topRoofCornice.castShadow = true;
scene.add(topRoofCornice);

const parapet = new THREE.Mesh(new THREE.BoxGeometry(18.2, 0.9, 6.2), limestoneMat);
parapet.position.set(0, 22.3, 0.6);
scene.add(parapet);

const centerUpperWall = new THREE.Mesh(new THREE.BoxGeometry(4.2, 8.2, 3.6), limestoneMat);
centerUpperWall.position.set(0, 17.5, 1.8);
centerUpperWall.castShadow = true;
scene.add(centerUpperWall);

const hotelPlaque = new THREE.Mesh(
  new THREE.BoxGeometry(7.2, 1.15, 0.24),
  new THREE.MeshBasicMaterial({ map: makePlaqueTexture("GRAND CITY HOTEL") })
);
hotelPlaque.position.set(0, 14.5, 3.72);
scene.add(hotelPlaque);

const entablature = new THREE.Mesh(new THREE.BoxGeometry(4.2, 1.5, 0.6), limestoneMat);
entablature.position.set(0, 6.05, 3.35);
entablature.castShadow = true;
scene.add(entablature);

const cornice = new THREE.Mesh(new THREE.BoxGeometry(4.7, 0.28, 0.92), limestoneTrimMat);
cornice.position.set(0, 6.9, 3.55);
cornice.castShadow = true;
scene.add(cornice);

for (let d = -9; d <= 9; d++) {
  const dentil = new THREE.Mesh(new THREE.BoxGeometry(0.12, 0.14, 0.18), limestoneTrimMat);
  dentil.position.set(d * 0.22, 6.7, 3.74);
  scene.add(dentil);
}

for (const side of [-1, 1]) {
  const corbel = new THREE.Mesh(new THREE.BoxGeometry(0.36, 0.95, 0.45), limestoneTrimMat);
  corbel.position.set(side * 1.92, 6.3, 3.65);
  corbel.castShadow = true;
  scene.add(corbel);

  const jamb = new THREE.Mesh(new THREE.BoxGeometry(0.38, 4.6, 0.35), limestoneTrimMat);
  jamb.position.set(side * 1.62, 3.1, 3.48);
  jamb.castShadow = true;
  scene.add(jamb);
}

// Grand Semicircular Arched Window (warm glowing interior light)
const archRectGlass = new THREE.Mesh(new THREE.BoxGeometry(3.6, 2.8, 0.2), litWinMatB);
archRectGlass.position.set(0, 8.6, 3.32);
scene.add(archRectGlass);

const archTopGlass = new THREE.Mesh(
  new THREE.CylinderGeometry(1.8, 1.8, 0.2, 32, 1, false, 0, Math.PI),
  litWinMatB
);
archTopGlass.rotation.x = Math.PI / 2;
archTopGlass.rotation.z = Math.PI / 2;
archTopGlass.position.set(0, 10.0, 3.32);
scene.add(archTopGlass);

const archFrameShape = new THREE.Shape();
archFrameShape.moveTo(-2.1, 7.05);
archFrameShape.lineTo(2.1, 7.05);
archFrameShape.lineTo(2.1, 13.5);
archFrameShape.lineTo(-2.1, 13.5);
archFrameShape.closePath();

const archHole = new THREE.Path();
archHole.moveTo(-1.8, 7.2);
archHole.lineTo(1.8, 7.2);
archHole.lineTo(1.8, 10.0);
archHole.absarc(0, 10.0, 1.8, 0, Math.PI, false);
archHole.closePath();
archFrameShape.holes.push(archHole);

const archSurround = new THREE.Mesh(
  new THREE.ExtrudeGeometry(archFrameShape, { depth: 0.45, bevelEnabled: false }),
  limestoneMat
);
archSurround.position.set(0, 0, 3.2);
archSurround.castShadow = true;
scene.add(archSurround);

for (let c = -2; c <= 2; c++) {
  const h = c === 0 ? 4.6 : Math.abs(c) === 1 ? 4.35 : 3.7;
  const vBar = new THREE.Mesh(new THREE.BoxGeometry(0.055, h, 0.08), ironMat);
  vBar.position.set(c * 0.72, 7.2 + h / 2, 3.46);
  scene.add(vBar);
}
for (let r = 0; r < 4; r++) {
  const hBar = new THREE.Mesh(new THREE.BoxGeometry(3.6, 0.055, 0.08), ironMat);
  hBar.position.set(0, 7.75 + r * 0.75, 3.46);
  scene.add(hBar);
}
const innerArchRing = new THREE.Mesh(new THREE.TorusGeometry(1.15, 0.045, 10, 28, Math.PI), ironMat);
innerArchRing.position.set(0, 9.95, 3.46);
scene.add(innerArchRing);

// Honey-Oak Wooden Door Frame & Transom Grille
const topWoodLintel = new THREE.Mesh(new THREE.BoxGeometry(2.85, 0.18, 0.28), woodMat);
topWoodLintel.position.set(0, 5.2, 3.28);
scene.add(topWoodLintel);

const transomDivider = new THREE.Mesh(new THREE.BoxGeometry(2.85, 0.14, 0.26), woodMat);
transomDivider.position.set(0, 4.45, 3.28);
scene.add(transomDivider);

for (const side of [-1, 1]) {
  const sideWood = new THREE.Mesh(new THREE.BoxGeometry(0.16, 4.5, 0.28), woodMat);
  sideWood.position.set(side * 1.36, 3.05, 3.28);
  scene.add(sideWood);
}

const transomGlass = new THREE.Mesh(
  new THREE.PlaneGeometry(2.55, 0.65),
  new THREE.MeshStandardMaterial({ color: 0xffe4ad, emissive: 0xffc66e, emissiveIntensity: 0.75, transparent: true, opacity: 0.72 })
);
transomGlass.position.set(0, 4.82, 3.28);
scene.add(transomGlass);

for (let g = -5; g <= 5; g++) {
  const bar = new THREE.Mesh(new THREE.BoxGeometry(0.035, 0.62, 0.06), ironMat);
  bar.position.set(g * 0.22, 4.82, 3.31);
  scene.add(bar);
}

// Hinged Wooden Double Doors
function createWoodDoorLeaf(width, height, hingeSide) {
  const pivot = new THREE.Group();
  const dir = hingeSide === "left" ? 1 : -1;

  const panel = new THREE.Mesh(new THREE.BoxGeometry(width, height, 0.11), woodMat);
  panel.position.set(dir * (width / 2), height / 2, 0);
  panel.castShadow = true;
  pivot.add(panel);

  for (const py of [0.85, 2.05, 3.05]) {
    const inset = new THREE.Mesh(new THREE.BoxGeometry(width * 0.68, 0.68, 0.14), woodDarkMat);
    inset.position.set(dir * (width / 2), py, 0);
    pivot.add(inset);
  }

  const handle = new THREE.Mesh(new THREE.CylinderGeometry(0.025, 0.025, 0.36, 12), brassMat);
  handle.position.set(dir * (width - 0.16), 1.3, 0.09);
  pivot.add(handle);

  return pivot;
}

const leftDoor = createWoodDoorLeaf(1.28, 3.6, "left");
leftDoor.position.set(-1.28, LOBBY_Y, 3.22);
scene.add(leftDoor);

const rightDoor = createWoodDoorLeaf(1.28, 3.6, "right");
rightDoor.position.set(1.28, LOBBY_Y, 3.22);
scene.add(rightDoor);

// Hanging Black Wrought-Iron Lantern (glowing warmly at night)
const lanternGroup = new THREE.Group();
lanternGroup.position.set(0, 5.8, 3.72);
const chain = new THREE.Mesh(new THREE.CylinderGeometry(0.025, 0.025, 0.9, 8), ironMat);
chain.position.y = 0.65;
const lanternCap = new THREE.Mesh(new THREE.ConeGeometry(0.32, 0.28, 12), ironMat);
lanternCap.position.y = 0.22;
const lanternGlass = new THREE.Mesh(
  new THREE.CylinderGeometry(0.24, 0.22, 0.62, 12),
  new THREE.MeshStandardMaterial({ color: 0xffe4aa, emissive: 0xffc668, emissiveIntensity: 1.8, roughness: 0.2 })
);
lanternGlass.position.y = -0.18;
const lanternBase = new THREE.Mesh(new THREE.CylinderGeometry(0.24, 0.12, 0.12, 12), ironMat);
lanternBase.position.y = -0.53;
lanternGroup.add(chain, lanternCap, lanternGlass, lanternBase);
scene.add(lanternGroup);

// ================= LOBBY INTERIOR & RECEPTIONIST DESK =================
const lobbyFloor = new THREE.Mesh(new THREE.PlaneGeometry(16, 16), marbleFloorMat);
lobbyFloor.rotation.x = -Math.PI / 2;
lobbyFloor.position.set(0, LOBBY_Y + 0.01, -4.5);
lobbyFloor.receiveShadow = true;
scene.add(lobbyFloor);

const lobbyCeiling = new THREE.Mesh(
  new THREE.PlaneGeometry(16, 16),
  new THREE.MeshStandardMaterial({ color: 0xf7e4ba, emissive: 0xffd58a, emissiveIntensity: 0.45, roughness: 0.5 })
);
lobbyCeiling.rotation.x = Math.PI / 2;
lobbyCeiling.position.set(0, LOBBY_Y + 5.2, -4.5);
scene.add(lobbyCeiling);

const lobbyBackWall = new THREE.Mesh(new THREE.BoxGeometry(16, 8, 0.4), walnutMat);
lobbyBackWall.position.set(0, LOBBY_Y + 4, -11.5);
scene.add(lobbyBackWall);

for (let row = 0; row < 3; row++) {
  for (let col = -4; col <= 4; col++) {
    const cubby = new THREE.Mesh(new THREE.BoxGeometry(0.45, 0.45, 0.12), brassMat);
    cubby.position.set(col * 0.7, LOBBY_Y + 2.3 + row * 0.7, -11.24);
    scene.add(cubby);
  }
}

const deskBase = new THREE.Mesh(new THREE.BoxGeometry(5.6, 1.32, 1.9), walnutMat);
deskBase.position.set(0, LOBBY_Y + 0.66, -6.55);
deskBase.castShadow = true;
deskBase.receiveShadow = true;
scene.add(deskBase);

const deskTop = new THREE.Mesh(new THREE.BoxGeometry(5.8, 0.1, 2.1), marbleTopMat);
deskTop.position.set(0, LOBBY_Y + 1.37, -6.55);
deskTop.receiveShadow = true;
scene.add(deskTop);

const bellGroup = new THREE.Group();
bellGroup.position.set(1.85, LOBBY_Y + 1.42, -5.9);
const bellBase = new THREE.Mesh(new THREE.CylinderGeometry(0.16, 0.18, 0.035, 24), brassMat);
bellBase.position.y = 0.018;
bellGroup.add(bellBase);
const bell = new THREE.Mesh(new THREE.SphereGeometry(0.13, 24, 16, 0, Math.PI * 2, 0, Math.PI / 2), brassMat);
bell.position.y = 0.035;
bell.castShadow = true;
bellGroup.add(bell);
const bellButton = new THREE.Mesh(new THREE.SphereGeometry(0.035, 16, 12), brassMat);
bellButton.position.y = 0.18;
bellGroup.add(bellButton);
bellGroup.userData = { id: "credits", label: "Ring the bell — Credits", baseY: bellGroup.position.y, baseZ: bellGroup.position.z, lift: 0 };
scene.add(bellGroup);


// ================= RECEPTIONIST "MANDY" BEHIND THE DESK =================
// ================= RECEPTIONIST "MANDY" =================

const mandyGroup = new THREE.Group();
mandyGroup.position.set(0, LOBBY_Y, -7.85);

const skinMat = new THREE.MeshStandardMaterial({
  color: 0xd9a17c,
  roughness: 0.65
});

const hairMat = new THREE.MeshStandardMaterial({
  color: 0x96703b,
  roughness: 0.8
});

const navyMat = new THREE.MeshStandardMaterial({
  color: 0x17263e,
  roughness: 0.55
});

const whiteMat = new THREE.MeshStandardMaterial({
  color: 0xf8f5ee,
  roughness: 0.65
});

const goldMat = new THREE.MeshStandardMaterial({
  color: 0xd8b26e,
  roughness: 0.3,
  metalness: 0.75
});

const eyeMat = new THREE.MeshStandardMaterial({
  color: 0x241a16,
  roughness: 0.5
});

const lipMat = new THREE.MeshStandardMaterial({
  color: 0x984d4d,
  roughness: 0.6
});

// ---------- UPPER BODY ----------

const torso = new THREE.Mesh(
  new THREE.CylinderGeometry(0.25, 0.23, 0.85, 32),
  navyMat
);

torso.position.set(0, 1.55, 0);
torso.castShadow = true;
mandyGroup.add(torso);

// Shoulders: give the blazer a more natural silhouette.
for (const side of [-1, 1]) {
  const shoulder = new THREE.Mesh(
    new THREE.SphereGeometry(0.145, 20, 16),
    navyMat
  );

  shoulder.scale.set(1.15, 0.75, 1);
  shoulder.position.set(side * 0.19, 1.85, 0);
  mandyGroup.add(shoulder);
}

// ---------- WHITE SHIRT ----------

const shirtShape = new THREE.Shape();

shirtShape.moveTo(-0.095, 1.91);
shirtShape.lineTo(0.095, 1.91);
shirtShape.lineTo(0.075, 1.43);
shirtShape.lineTo(-0.075, 1.43);
shirtShape.closePath();

const shirt = new THREE.Mesh(
  new THREE.ShapeGeometry(shirtShape),
  whiteMat
);

shirt.position.z = 0.225;
mandyGroup.add(shirt);

// Shirt collar: two properly shaped pieces.
function makeCollar(side) {
  const shape = new THREE.Shape();

  shape.moveTo(0, 0);
  shape.lineTo(side * 0.13, 0.08);
  shape.lineTo(side * 0.085, -0.12);
  shape.lineTo(side * 0.015, -0.055);
  shape.closePath();

  const collar = new THREE.Mesh(
    new THREE.ShapeGeometry(shape),
    whiteMat
  );

  collar.position.set(side * 0.045, 1.91, 0.255);
  collar.castShadow = true;

  mandyGroup.add(collar);
}

makeCollar(-1);
makeCollar(1);

// ---------- BLAZER LAPELS ----------

function makeLapel(side) {
  const shape = new THREE.Shape();

  shape.moveTo(0, 1.91);
  shape.lineTo(side * 0.19, 1.80);
  shape.lineTo(side * 0.12, 1.43);
  shape.lineTo(side * 0.025, 1.67);
  shape.closePath();

  const lapel = new THREE.Mesh(
    new THREE.ShapeGeometry(shape),
    navyMat
  );

  lapel.position.z = 0.265;
  mandyGroup.add(lapel);

  // Gold trim follows the lapel edge.
  const points = [
    new THREE.Vector3(0, 1.91, 0.275),
    new THREE.Vector3(side * 0.19, 1.80, 0.275),
    new THREE.Vector3(side * 0.12, 1.43, 0.275)
  ];

  const trim = new THREE.Mesh(
    new THREE.TubeGeometry(
      new THREE.CatmullRomCurve3(points),
      24,
      0.008,
      6,
      false
    ),
    goldMat
  );

  mandyGroup.add(trim);
}

makeLapel(-1);
makeLapel(1);

// ---------- GOLD BUTTONS ----------

for (const y of [1.57, 1.43]) {
  const button = new THREE.Mesh(
    new THREE.SphereGeometry(0.022, 16, 12),
    goldMat
  );

  button.position.set(0, y, 0.26);
  mandyGroup.add(button);
}

// ---------- MANDY NAME TAG ----------

const nametag = new THREE.Mesh(
  new THREE.BoxGeometry(0.19, 0.065, 0.025),
  goldMat
);

nametag.position.set(0.14, 1.68, 0.28);
nametag.rotation.y = -0.12;
mandyGroup.add(nametag);

// Name text.
const nameCanvas = document.createElement("canvas");
nameCanvas.width = 512;
nameCanvas.height = 160;

const nameCtx = nameCanvas.getContext("2d");

nameCtx.fillStyle = "#d8b26e";
nameCtx.fillRect(0, 0, 512, 160);

nameCtx.fillStyle = "#302313";
nameCtx.font = "bold 90px Georgia";
nameCtx.textAlign = "center";
nameCtx.textBaseline = "middle";
nameCtx.fillText("Mandy", 256, 82);

const nameTexture = new THREE.CanvasTexture(nameCanvas);
nameTexture.colorSpace = THREE.SRGBColorSpace;

const nameText = new THREE.Mesh(
  new THREE.PlaneGeometry(0.17, 0.052),
  new THREE.MeshBasicMaterial({
    map: nameTexture,
    transparent: false
  })
);

nameText.position.set(0.14, 1.68, 0.295);
nameText.rotation.y = -0.12;
mandyGroup.add(nameText);

// ---------- LOWER BODY ----------

const skirt = new THREE.Mesh(
  new THREE.CylinderGeometry(0.22, 0.27, 0.9, 24),
  navyMat
);

skirt.position.y = 0.65;
mandyGroup.add(skirt);

// ---------- ARMS ----------

for (const side of [-1, 1]) {
  const arm = new THREE.Mesh(
    new THREE.CylinderGeometry(0.065, 0.075, 0.65, 16),
    navyMat
  );

  arm.position.set(side * 0.29, 1.55, 0.04);
  arm.rotation.z = side * 0.15;
  arm.rotation.x = -0.3;
  arm.castShadow = true;

  mandyGroup.add(arm);

  const hand = new THREE.Mesh(
    new THREE.SphereGeometry(0.065, 16, 12),
    skinMat
  );

  hand.position.set(side * 0.34, 1.28, 0.18);
  mandyGroup.add(hand);
}

// ---------- NECK ----------

const neck = new THREE.Mesh(
  new THREE.CylinderGeometry(0.065, 0.075, 0.18, 20),
  skinMat
);

neck.position.y = 2.02;
mandyGroup.add(neck);

// ---------- HEAD ----------

const headGroup = new THREE.Group();
headGroup.position.set(0, 2.20, 0);

const head = new THREE.Mesh(
  new THREE.SphereGeometry(0.18, 32, 24),
  skinMat
);

head.scale.set(0.92, 1.08, 0.95);
head.castShadow = true;
headGroup.add(head);

// Eyes.
for (const side of [-1, 1]) {
  const eye = new THREE.Mesh(
    new THREE.SphereGeometry(0.014, 12, 10),
    eyeMat
  );

  eye.position.set(side * 0.057, 0.025, 0.157);
  headGroup.add(eye);
}

// Small nose.
const nose = new THREE.Mesh(
  new THREE.SphereGeometry(0.022, 12, 10),
  skinMat
);

nose.scale.set(0.8, 0.85, 0.8);
nose.position.set(0, -0.015, 0.173);
headGroup.add(nose);

// Natural curved smile.
const smilePoints = [
  new THREE.Vector3(-0.035, -0.065, 0.16),
  new THREE.Vector3(0, -0.078, 0.17),
  new THREE.Vector3(0.035, -0.065, 0.16)
];

const smile = new THREE.Mesh(
  new THREE.TubeGeometry(
    new THREE.CatmullRomCurve3(smilePoints),
    12,
    0.005,
    6,
    false
  ),
  lipMat
);

headGroup.add(smile);

// ---------- SHOULDER-LENGTH BROWN HAIR ----------

// Hair cap covering the top and back of the head.
const hairCap = new THREE.Mesh(
  new THREE.SphereGeometry(
    0.19,
    32,
    24,
    0,
    Math.PI * 2,
    0,
    Math.PI * 0.60
  ),
  hairMat
);

hairCap.position.set(0, 0.035, -0.025);
headGroup.add(hairCap);

// Back hair extending down to the shoulders.
const backHair = new THREE.Mesh(
  new THREE.SphereGeometry(0.18, 24, 20),
  hairMat
);

backHair.scale.set(1.05, 1.35, 0.65);
backHair.position.set(0, -0.17, -0.075);
headGroup.add(backHair);

// Side locks framing the face.
for (const side of [-1, 1]) {
  const lock = new THREE.Mesh(
    new THREE.SphereGeometry(0.075, 20, 16),
    hairMat
  );

  lock.scale.set(0.85, 2.0, 0.85);
  lock.position.set(side * 0.145, -0.12, 0.035);

  headGroup.add(lock);

  // Slightly rounded hair ends.
  const end = new THREE.Mesh(
    new THREE.SphereGeometry(0.07, 16, 12),
    hairMat
  );

  end.position.set(side * 0.145, -0.30, 0.035);
  headGroup.add(end);
}

mandyGroup.add(headGroup);

scene.add(mandyGroup);
// Interactive 3D Dossier Folders & H2 Registry Ledger on the Desk
const interactiveItems = [bellGroup];

function createDossier({ id, label, title, subtitle, color, x, z, rotY }) {
  const group = new THREE.Group();
  const baseY = LOBBY_Y + 1.44;
  group.position.set(x, baseY, z);
  group.rotation.y = rotY;

  const coverMat = new THREE.MeshStandardMaterial({
    map: makeLabelTexture(title, subtitle, color),
    roughness: 0.48,
  });
  const bodyMat = new THREE.MeshStandardMaterial({ color, roughness: 0.58 });
  const pagesMat = new THREE.MeshStandardMaterial({ color: 0xfaf5ea, roughness: 0.85 });

  const folderMesh = new THREE.Mesh(
    new THREE.BoxGeometry(0.78, 0.055, 0.98),
    [bodyMat, bodyMat, coverMat, bodyMat, pagesMat, bodyMat]
  );
  folderMesh.castShadow = true;
  folderMesh.receiveShadow = true;
  group.add(folderMesh);

  const tab = new THREE.Mesh(new THREE.BoxGeometry(0.28, 0.03, 0.12), bodyMat);
  tab.position.set(-0.22, 0.015, -0.52);
  group.add(tab);

  group.userData = { id, label, baseY, baseZ: z, lift: 0 };
  scene.add(group);
  interactiveItems.push(group);
  return group;
}

createDossier({
  id: "clustering",
  label: "Clustering Dossier (Task C)",
  title: "CLUSTERING",
  subtitle: "Task C • Segments",
  color: "#1f6b5c",
  x: -0.98,
  z: -6.45,
  rotY: 0.12,
});

createDossier({
  id: "classification",
  label: "Classification Dossier (Task B)",
  title: "CLASSIFY",
  subtitle: "Task B • IsCanceled",
  color: "#8f2d2d",
  x: 0.0,
  z: -6.38,
  rotY: 0.0,
});

createDossier({
  id: "regression",
  label: "Regression Dossier (Task A)",
  title: "REGRESSION",
  subtitle: "Task A • Predict ADR",
  color: "#1f4e78",
  x: 0.98,
  z: -6.45,
  rotY: -0.12,
});

createDossier({
  id: "dataset",
  label: "H2 Registry (Dataset & EDA)",
  title: "H2 REGISTRY",
  subtitle: "Dataset & EDA",
  color: "#5c4632",
  x: -2.05,
  z: -6.25,
  rotY: 0.28,
});

let appState = "exterior";
let transitionT = 0;
let activeDossierId = null;
let hoveredItem = null;

const raycaster = new THREE.Raycaster();
const pointer = new THREE.Vector2();

function easeInOutCubic(t) {
  return t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2;
}

export function enterHotel() {
  if (appState !== "exterior") return;
  appState = "entering";
  transitionT = 0;
  exteriorHud.classList.add("hidden");
}

export function exitHotel() {
  appState = "exterior";
  activeDossierId = null;
  deskHud.classList.add("hidden");
  hoverTooltip.classList.add("hidden");
  exteriorHud.classList.remove("hidden");
  leftDoor.rotation.y = 0;
  rightDoor.rotation.y = 0;
  camera.position.copy(POSES.exterior.pos);
  currentLook.copy(POSES.exterior.look);
  camera.lookAt(currentLook);
}

export function setReadingState(dossierId) {
  activeDossierId = dossierId;
  appState = dossierId ? "reading" : "desk";
  if (dossierId) {
    hoverTooltip.classList.add("hidden");
  }
}

document.getElementById("enter-hotel-btn").addEventListener("click", enterHotel);
document.getElementById("exit-hotel-btn").addEventListener("click", exitHotel);

window.addEventListener("pointermove", (e) => {
  pointer.x = (e.clientX / window.innerWidth) * 2 - 1;
  pointer.y = -(e.clientY / window.innerHeight) * 2 + 1;

  if (appState !== "desk") {
    canvas.style.cursor = appState === "exterior" ? "pointer" : "default";
    hoverTooltip.classList.add("hidden");
    hoveredItem = null;
    return;
  }

  raycaster.setFromCamera(pointer, camera);
  const hits = raycaster.intersectObjects(interactiveItems, true);
  if (hits.length > 0) {
    let obj = hits[0].object;
    while (obj.parent && !obj.userData.id) obj = obj.parent;
    hoveredItem = obj;
    canvas.style.cursor = "pointer";
    hoverTooltip.textContent = obj.userData.label;
    hoverTooltip.style.left = `${e.clientX}px`;
    hoverTooltip.style.top = `${e.clientY}px`;
    hoverTooltip.classList.remove("hidden");
  } else {
    hoveredItem = null;
    canvas.style.cursor = "default";
    hoverTooltip.classList.add("hidden");
  }
});

let bellAudioCtx = null;
function ringBell() {
  try {
    bellAudioCtx ??= new (window.AudioContext || window.webkitAudioContext)();
    if (bellAudioCtx.state === "suspended") bellAudioCtx.resume();
    const t = bellAudioCtx.currentTime;
    for (const [freq, gain, decay] of [[2093, 0.22, 1.4], [2637, 0.10, 0.9], [3520, 0.05, 0.5]]) {
      const osc = bellAudioCtx.createOscillator();
      const env = bellAudioCtx.createGain();
      osc.type = "sine";
      osc.frequency.value = freq;
      env.gain.setValueAtTime(gain, t);
      env.gain.exponentialRampToValueAtTime(0.0001, t + decay);
      osc.connect(env).connect(bellAudioCtx.destination);
      osc.start(t);
      osc.stop(t + decay);
    }
  } catch { /* sound is decoration; never block the credits panel */ }
}

window.addEventListener("click", () => {
  if (appState === "exterior") {
    raycaster.setFromCamera(pointer, camera);
    const doorHits = raycaster.intersectObjects([leftDoor, rightDoor], true);
    if (doorHits.length > 0) enterHotel();
    return;
  }

  if (appState === "desk" && hoveredItem) {
    const id = hoveredItem.userData.id;
    if (id === "credits") ringBell();
    setReadingState(id);
    window.dispatchEvent(new CustomEvent("open-dossier", { detail: { id } }));
  }
});

window.addEventListener("resize", () => {
  camera.aspect = window.innerWidth / window.innerHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(window.innerWidth, window.innerHeight);
});

const clock = new THREE.Clock();

function animate() {
  requestAnimationFrame(animate);
  const dt = Math.min(clock.getDelta(), 0.05);
  const elapsed = clock.getElapsedTime();

  // Gentle idle motion for receptionist Mandy
// Mandy's gentle idle breathing and head movement.
  const breathing = Math.sin(elapsed * 1.6);

  torso.scale.y = 1 + breathing * 0.008;

  headGroup.rotation.y = Math.sin(elapsed * 0.7) * 0.035;

  mandyGroup.position.y = LOBBY_Y + breathing * 0.004;

  if (appState === "exterior") {
    camera.position.x = Math.sin(elapsed * 0.4) * 0.55;
    camera.position.y = POSES.exterior.pos.y + Math.sin(elapsed * 0.65) * 0.08;
    camera.lookAt(POSES.exterior.look);
  } else if (appState === "entering") {
    transitionT = Math.min(transitionT + dt * 0.4, 1);
    const e = easeInOutCubic(transitionT);

    const doorOpen = easeInOutCubic(Math.min(e * 2.0, 1));
    leftDoor.rotation.y = doorOpen * 1.42;
    rightDoor.rotation.y = -doorOpen * 1.42;

    if (e < 0.55) {
      const k = easeInOutCubic(e / 0.55);
      camera.position.lerpVectors(POSES.exterior.pos, POSES.doorway.pos, k);
      currentLook.lerpVectors(POSES.exterior.look, POSES.doorway.look, k);
    } else {
      const k = easeInOutCubic((e - 0.55) / 0.45);
      camera.position.lerpVectors(POSES.doorway.pos, POSES.desk.pos, k);
      currentLook.lerpVectors(POSES.doorway.look, POSES.desk.look, k);
    }
    camera.lookAt(currentLook);

    if (transitionT >= 1) {
      appState = "desk";
      deskHud.classList.remove("hidden");
    }
  } else if (appState === "desk" || appState === "reading") {
    const targetCamX = pointer.x * 0.14;
    camera.position.x += (targetCamX - camera.position.x) * 0.06;
    camera.lookAt(POSES.desk.look);

    for (const item of interactiveItems) {
      const isSelected = activeDossierId === item.userData.id;
      const isHovered = appState === "desk" && hoveredItem === item;
      const targetLift = isSelected ? 1.0 : isHovered ? 0.25 : 0.0;
      item.userData.lift += (targetLift - item.userData.lift) * 0.12;

      const l = item.userData.lift;
      if (item.userData.id === "credits") {
        const ring = isHovered ? 1 + Math.sin(elapsed * 28) * 0.06 : 1;
        item.scale.set(ring, 1, ring);
        continue;
      }
      item.position.y = item.userData.baseY + l * 0.55;
      item.position.z = item.userData.baseZ + l * 0.72;
      item.rotation.x = l * 0.78;
    }
  }

  renderer.render(scene, camera);
}

animate();
