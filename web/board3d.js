// Interactive Three.js r186 3D Staunton chessboard with procedural geometry,
// canvas PBR textures, soft shadows, spring-arc move animation, and raycast picking.

import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";

const FILES = ["a", "b", "c", "d", "e", "f", "g", "h"];
const BOARD_TOP_Y = 0.0;
const SQ_SIZE = 1.0;

function sqToWorld(sq) {
  const rank = sq >> 3;
  const file = sq & 7;
  return { x: file - 3.5, z: 3.5 - rank };
}

function makeWoodTexture(baseHex, grainHex, lightVariance, seed) {
  const canvas = document.createElement("canvas");
  canvas.width = 256;
  canvas.height = 256;
  const ctx = canvas.getContext("2d");
  ctx.fillStyle = baseHex;
  ctx.fillRect(0, 0, 256, 256);

  let s = seed >>> 0;
  const rand = () => {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
    return s / 0x100000000;
  };

  ctx.strokeStyle = grainHex;
  for (let i = 0; i < 64; i += 1) {
    const yBase = rand() * 256;
    ctx.globalAlpha = 0.04 + rand() * lightVariance;
    ctx.lineWidth = 0.8 + rand() * 2.4;
    ctx.beginPath();
    ctx.moveTo(0, yBase);
    for (let x = 0; x <= 256; x += 32) {
      const wave = Math.sin((x / 256) * Math.PI * 2 + i * 0.4) * (1.2 + rand() * 2.5);
      ctx.lineTo(x, yBase + wave);
    }
    ctx.stroke();
  }
  ctx.globalAlpha = 1;
  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.anisotropy = 4;
  return tex;
}

function makeCoordTexture(label, fgColor, bgColor) {
  const canvas = document.createElement("canvas");
  canvas.width = 64;
  canvas.height = 64;
  const ctx = canvas.getContext("2d");
  ctx.fillStyle = bgColor;
  ctx.fillRect(0, 0, 64, 64);
  ctx.fillStyle = fgColor;
  ctx.font = "600 28px 'JetBrains Mono', ui-monospace, monospace";
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.fillText(label, 32, 34);
  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

function latheFromProfile(pairs, segments = 32) {
  const pts = pairs.map(([r, y]) => new THREE.Vector2(r, y));
  const geo = new THREE.LatheGeometry(pts, segments);
  geo.computeVertexNormals();
  return geo;
}

function buildPieceGeometries() {
  const pawn = latheFromProfile([
    [0.0, 0.0],
    [0.32, 0.0],
    [0.33, 0.04],
    [0.29, 0.09],
    [0.24, 0.14],
    [0.14, 0.34],
    [0.12, 0.48],
    [0.20, 0.51],
    [0.11, 0.55],
    [0.16, 0.66],
    [0.15, 0.74],
    [0.08, 0.80],
    [0.0, 0.82],
  ]);

  const rookBase = latheFromProfile([
    [0.0, 0.0],
    [0.35, 0.0],
    [0.36, 0.05],
    [0.31, 0.11],
    [0.26, 0.17],
    [0.22, 0.48],
    [0.20, 0.68],
    [0.28, 0.74],
    [0.29, 0.90],
    [0.21, 0.90],
    [0.21, 0.81],
    [0.0, 0.81],
  ]);

  const bishop = latheFromProfile([
    [0.0, 0.0],
    [0.34, 0.0],
    [0.35, 0.05],
    [0.30, 0.10],
    [0.23, 0.18],
    [0.15, 0.46],
    [0.14, 0.62],
    [0.24, 0.66],
    [0.13, 0.70],
    [0.21, 0.86],
    [0.18, 0.98],
    [0.09, 1.11],
    [0.05, 1.14],
    [0.08, 1.20],
    [0.0, 1.25],
  ]);

  const queenBase = latheFromProfile([
    [0.0, 0.0],
    [0.37, 0.0],
    [0.38, 0.05],
    [0.32, 0.11],
    [0.25, 0.20],
    [0.17, 0.56],
    [0.16, 0.78],
    [0.27, 0.83],
    [0.15, 0.88],
    [0.23, 1.12],
    [0.28, 1.24],
    [0.16, 1.21],
    [0.12, 1.32],
    [0.05, 1.37],
    [0.0, 1.40],
  ]);

  const kingBase = latheFromProfile([
    [0.0, 0.0],
    [0.39, 0.0],
    [0.40, 0.06],
    [0.34, 0.12],
    [0.27, 0.22],
    [0.18, 0.62],
    [0.17, 0.88],
    [0.29, 0.94],
    [0.17, 1.00],
    [0.26, 1.22],
    [0.29, 1.33],
    [0.18, 1.42],
    [0.0, 1.44],
  ]);

  const knightPedestal = latheFromProfile([
    [0.0, 0.0],
    [0.35, 0.0],
    [0.36, 0.05],
    [0.31, 0.11],
    [0.25, 0.18],
    [0.22, 0.24],
    [0.0, 0.24],
  ]);

  // Sculpted knight silhouette extruded symmetrically with bevels
  const knightShape = new THREE.Shape();
  knightShape.moveTo(-0.20, 0.0);
  knightShape.lineTo(0.20, 0.0);
  knightShape.quadraticCurveTo(0.22, 0.20, 0.14, 0.36);
  knightShape.quadraticCurveTo(0.08, 0.50, 0.18, 0.56);
  knightShape.quadraticCurveTo(0.28, 0.60, 0.24, 0.68);
  knightShape.lineTo(0.14, 0.74);
  knightShape.quadraticCurveTo(0.10, 0.86, 0.02, 0.89);
  knightShape.lineTo(-0.04, 0.97); // ear
  knightShape.lineTo(-0.09, 0.86);
  knightShape.quadraticCurveTo(-0.24, 0.72, -0.27, 0.44); // mane arch
  knightShape.quadraticCurveTo(-0.28, 0.18, -0.20, 0.0);

  const knightHead = new THREE.ExtrudeGeometry(knightShape, {
    depth: 0.18,
    bevelEnabled: true,
    bevelThickness: 0.045,
    bevelSize: 0.035,
    bevelSegments: 3,
    curveSegments: 16,
  });
  knightHead.translate(0, 0.21, -0.09);
  knightHead.computeVertexNormals();

  return {
    pawn,
    rookBase,
    bishop,
    queenBase,
    kingBase,
    knightPedestal,
    knightHead,
    merlon: new THREE.BoxGeometry(0.10, 0.10, 0.07),
    coronetPearl: new THREE.SphereGeometry(0.045, 14, 10),
    crossVert: new THREE.BoxGeometry(0.065, 0.24, 0.065),
    crossHoriz: new THREE.BoxGeometry(0.18, 0.065, 0.065),
  };
}

export class Board3D {
  constructor(container, callbacks) {
    this.container = container;
    this.onSquareClick = callbacks.onSquareClick;
    this.flipped = false;
    this.disposed = false;
    this.lastBoard = Array(64).fill(null);
    this.pieceGroups = new Map(); // sq -> THREE.Group
    this.animations = [];
    this.pickMeshes = [];
    this.overlayMeshes = new Map(); // sq -> { sel, last, legalQ, legalC, check }
    this.checkSq = -1;
    this.cameraGoal = null;
    this.pointerDownPos = null;
    this.raycaster = new THREE.Raycaster();
    this.pointer = new THREE.Vector2();
    this.timer = new THREE.Timer();
    this.timer.connect(document);

    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(0x101318);
    this.scene.fog = new THREE.Fog(0x101318, 16, 30);

    const width = Math.max(container.clientWidth, 320);
    const height = Math.max(container.clientHeight, 320);

    this.camera = new THREE.PerspectiveCamera(36, width / height, 0.1, 60);
    this.camera.position.set(0, 10.6, 11.4);

    this.renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: "high-performance" });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.setSize(width, height);
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = THREE.PCFShadowMap;
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.12;
    container.appendChild(this.renderer.domElement);

    this.renderer.domElement.addEventListener("webglcontextlost", (e) => {
      e.preventDefault();
    });

    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.08;
    this.controls.enablePan = false;
    this.controls.minDistance = 7.5;
    this.controls.maxDistance = 22;
    this.controls.minPolarAngle = 0.25;
    this.controls.maxPolarAngle = Math.PI * 0.45;
    this.controls.target.set(0, 0.0, 0);
    this.controls.update();

    this.geoms = buildPieceGeometries();
    this.textures = [];
    this.materials = this.#createMaterials();

    this.#buildLighting();
    this.#buildBoard();
    this.#buildOverlays();

    this.piecesRoot = new THREE.Group();
    this.scene.add(this.piecesRoot);

    this.arrowsRoot = new THREE.Group();
    this.scene.add(this.arrowsRoot);

    this.#bindEvents();
    this.renderer.setAnimationLoop(() => this.#animate());
  }

  #createMaterials() {
    const lightTex = makeWoodTexture("#e3d9c5", "#b8aa90", 0.08, 1337);
    const darkTex = makeWoodTexture("#5d6b57", "#3f4a3a", 0.09, 4242);
    const frameTex = makeWoodTexture("#2b211a", "#17110d", 0.14, 9001);
    this.textures.push(lightTex, darkTex, frameTex);

    return {
      lightSq: new THREE.MeshStandardMaterial({ map: lightTex, roughness: 0.44, metalness: 0.02 }),
      darkSq: new THREE.MeshStandardMaterial({ map: darkTex, roughness: 0.48, metalness: 0.04 }),
      frame: new THREE.MeshStandardMaterial({ map: frameTex, roughness: 0.52, metalness: 0.06 }),
      brass: new THREE.MeshStandardMaterial({ color: 0xc99c58, roughness: 0.28, metalness: 0.85 }),
      table: new THREE.MeshStandardMaterial({ color: 0x13161c, roughness: 0.92, metalness: 0.02 }),
      whitePiece: new THREE.MeshPhysicalMaterial({
        color: 0xf1eadc,
        roughness: 0.34,
        metalness: 0.02,
        clearcoat: 0.22,
        clearcoatRoughness: 0.28,
      }),
      blackPiece: new THREE.MeshPhysicalMaterial({
        color: 0x333842,
        roughness: 0.28,
        metalness: 0.12,
        clearcoat: 0.36,
        clearcoatRoughness: 0.22,
      }),
      selOverlay: new THREE.MeshBasicMaterial({
        color: 0xd4a359,
        transparent: true,
        opacity: 0.52,
        depthWrite: false,
      }),
      lastOverlay: new THREE.MeshBasicMaterial({
        color: 0xd4a359,
        transparent: true,
        opacity: 0.26,
        depthWrite: false,
      }),
      legalQuiet: new THREE.MeshBasicMaterial({
        color: 0x181b21,
        transparent: true,
        opacity: 0.42,
        depthWrite: false,
      }),
      legalCapture: new THREE.MeshBasicMaterial({
        color: 0xd4a359,
        transparent: true,
        opacity: 0.82,
        depthWrite: false,
      }),
      checkRing: new THREE.MeshBasicMaterial({
        color: 0xe04f47,
        transparent: true,
        opacity: 0.85,
        depthWrite: false,
      }),
    };
  }

  #buildLighting() {
    const hemi = new THREE.HemisphereLight(0xcddbf0, 0x3b3127, 0.95);
    this.scene.add(hemi);

    const key = new THREE.DirectionalLight(0xfff4e0, 2.7);
    key.position.set(5.5, 12, 6.2);
    key.castShadow = true;
    key.shadow.mapSize.set(1024, 1024);
    key.shadow.radius = 2.5;
    key.shadow.camera.near = 2;
    key.shadow.camera.far = 26;
    const d = 5.6;
    key.shadow.camera.left = -d;
    key.shadow.camera.right = d;
    key.shadow.camera.top = d;
    key.shadow.camera.bottom = -d;
    key.shadow.bias = -0.0005;
    key.shadow.normalBias = 0.025;
    this.scene.add(key);

    // Cool back rim carves dark ebony silhouettes against the backdrop.
    const rim = new THREE.DirectionalLight(0xb2c9f0, 1.35);
    rim.position.set(-6, 6.2, -7.5);
    this.scene.add(rim);

    const table = new THREE.Mesh(new THREE.CircleGeometry(18, 64), this.materials.table);
    table.rotation.x = -Math.PI / 2;
    table.position.y = -0.44;
    table.receiveShadow = true;
    this.scene.add(table);
  }

  #buildBoard() {
    const sqGeo = new THREE.BoxGeometry(SQ_SIZE, 0.16, SQ_SIZE);
    for (let sq = 0; sq < 64; sq += 1) {
      const rank = sq >> 3;
      const file = sq & 7;
      const isLight = (rank + file) % 2 === 1;
      const { x, z } = sqToWorld(sq);
      const mesh = new THREE.Mesh(sqGeo, isLight ? this.materials.lightSq : this.materials.darkSq);
      mesh.position.set(x, -0.08, z);
      mesh.receiveShadow = true;
      mesh.userData = { sq };
      this.scene.add(mesh);
      this.pickMeshes.push(mesh);
    }

    // Walnut outer plinth + subtle brushed-brass trim ring
    const plinth = new THREE.Mesh(new THREE.BoxGeometry(9.06, 0.36, 9.06), this.materials.frame);
    plinth.position.set(0, -0.26, 0);
    plinth.receiveShadow = true;
    plinth.castShadow = true;
    this.scene.add(plinth);

    // 4 thin inlaid brass border strips frame the 8x8 wood squares without occluding them.
    const railH = 0.17;
    const railW = 0.055;
    const hRailGeo = new THREE.BoxGeometry(8.11, railH, railW);
    const vRailGeo = new THREE.BoxGeometry(railW, railH, 8.0);
    for (const zSign of [-1, 1]) {
      const m = new THREE.Mesh(hRailGeo, this.materials.brass);
      m.position.set(0, -0.085, zSign * 4.0275);
      m.receiveShadow = true;
      this.scene.add(m);
    }
    for (const xSign of [-1, 1]) {
      const m = new THREE.Mesh(vRailGeo, this.materials.brass);
      m.position.set(xSign * 4.0275, -0.085, 0);
      m.receiveShadow = true;
      this.scene.add(m);
    }

    // Subtle engraved file & rank coordinates along the walnut lip
    const labelGeo = new THREE.PlaneGeometry(0.38, 0.38);
    for (let i = 0; i < 8; i += 1) {
      const fTex = makeCoordTexture(FILES[i], "#b59d78", "#2b211a");
      const rTex = makeCoordTexture(String(i + 1), "#b59d78", "#2b211a");
      this.textures.push(fTex, rTex);
      const fMat = new THREE.MeshBasicMaterial({ map: fTex });
      const rMat = new THREE.MeshBasicMaterial({ map: rTex });

      const fSouth = new THREE.Mesh(labelGeo, fMat);
      fSouth.rotation.x = -Math.PI / 2;
      fSouth.position.set(i - 3.5, -0.072, 4.28);
      this.scene.add(fSouth);

      const fNorth = new THREE.Mesh(labelGeo, fMat);
      fNorth.rotation.x = -Math.PI / 2;
      fNorth.rotation.z = Math.PI;
      fNorth.position.set(i - 3.5, -0.072, -4.28);
      this.scene.add(fNorth);

      const rWest = new THREE.Mesh(labelGeo, rMat);
      rWest.rotation.x = -Math.PI / 2;
      rWest.position.set(-4.28, -0.072, 3.5 - i);
      this.scene.add(rWest);

      const rEast = new THREE.Mesh(labelGeo, rMat);
      rEast.rotation.x = -Math.PI / 2;
      rEast.rotation.z = Math.PI;
      rEast.position.set(4.28, -0.072, 3.5 - i);
      this.scene.add(rEast);
    }
  }

  #buildOverlays() {
    const sqPlane = new THREE.PlaneGeometry(0.98, 0.98);
    const dotGeo = new THREE.CircleGeometry(0.16, 24);
    const capRingGeo = new THREE.RingGeometry(0.32, 0.43, 32);
    const checkGeo = new THREE.RingGeometry(0.34, 0.46, 32);

    for (let sq = 0; sq < 64; sq += 1) {
      const { x, z } = sqToWorld(sq);
      const makeLayer = (geo, mat, y) => {
        const m = new THREE.Mesh(geo, mat);
        m.rotation.x = -Math.PI / 2;
        m.position.set(x, y, z);
        m.visible = false;
        this.scene.add(m);
        return m;
      };
      this.overlayMeshes.set(sq, {
        sel: makeLayer(sqPlane, this.materials.selOverlay, BOARD_TOP_Y + 0.006),
        last: makeLayer(sqPlane, this.materials.lastOverlay, BOARD_TOP_Y + 0.004),
        legalQ: makeLayer(dotGeo, this.materials.legalQuiet, BOARD_TOP_Y + 0.01),
        legalC: makeLayer(capRingGeo, this.materials.legalCapture, BOARD_TOP_Y + 0.012),
        check: makeLayer(checkGeo, this.materials.checkRing, BOARD_TOP_Y + 0.014),
      });
    }
  }

  #createPieceMesh(ch) {
    const isWhite = ch === ch.toUpperCase();
    const mat = isWhite ? this.materials.whitePiece : this.materials.blackPiece;
    const kind = ch.toLowerCase();
    const group = new THREE.Group();
    const add = (geo, x = 0, y = 0, z = 0, ry = 0) => {
      const m = new THREE.Mesh(geo, mat);
      m.position.set(x, y, z);
      m.rotation.y = ry;
      m.castShadow = true;
      m.receiveShadow = true;
      group.add(m);
      return m;
    };

    switch (kind) {
      case "p":
        add(this.geoms.pawn);
        break;
      case "r": {
        add(this.geoms.rookBase);
        for (let i = 0; i < 6; i += 1) {
          const a = (i / 6) * Math.PI * 2;
          add(this.geoms.merlon, Math.cos(a) * 0.24, 0.93, Math.sin(a) * 0.24, -a + Math.PI / 2);
        }
        break;
      }
      case "n": {
        add(this.geoms.knightPedestal);
        const head = add(this.geoms.knightHead);
        // White knights face north (-Z), Black knights face south (+Z)
        head.rotation.y = isWhite ? Math.PI / 2 : -Math.PI / 2;
        break;
      }
      case "b":
        add(this.geoms.bishop);
        break;
      case "q": {
        add(this.geoms.queenBase);
        for (let i = 0; i < 8; i += 1) {
          const a = (i / 8) * Math.PI * 2;
          add(this.geoms.coronetPearl, Math.cos(a) * 0.27, 1.26, Math.sin(a) * 0.27);
        }
        break;
      }
      case "k":
        add(this.geoms.kingBase);
        add(this.geoms.crossVert, 0, 1.54, 0);
        add(this.geoms.crossHoriz, 0, 1.57, 0);
        break;
      default:
        break;
    }
    group.userData = { piece: ch };
    return group;
  }

  #bindEvents() {
    this._onResize = () => this.resize();
    window.addEventListener("resize", this._onResize);

    this._onPointerDown = (e) => {
      this.pointerDownPos = { x: e.clientX, y: e.clientY };
    };
    this._onPointerUp = (e) => {
      if (!this.pointerDownPos) return;
      const dist = Math.hypot(e.clientX - this.pointerDownPos.x, e.clientY - this.pointerDownPos.y);
      this.pointerDownPos = null;
      if (dist > 6) return; // User orbited camera instead of clicking a square

      const rect = this.renderer.domElement.getBoundingClientRect();
      this.pointer.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
      this.pointer.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;
      this.raycaster.setFromCamera(this.pointer, this.camera);

      // Check pieces first so clicking the upper half of a tall king/queen picks its square.
      const pieceHits = this.raycaster.intersectObjects(this.piecesRoot.children, true);
      if (pieceHits.length > 0) {
        let obj = pieceHits[0].object;
        while (obj && obj.parent !== this.piecesRoot) obj = obj.parent;
        if (obj && typeof obj.userData.sq === "number") {
          this.onSquareClick?.(obj.userData.sq);
          return;
        }
      }

      const sqHits = this.raycaster.intersectObjects(this.pickMeshes, false);
      if (sqHits.length > 0) {
        this.onSquareClick?.(sqHits[0].object.userData.sq);
      }
    };

    this.renderer.domElement.addEventListener("pointerdown", this._onPointerDown);
    this.renderer.domElement.addEventListener("pointerup", this._onPointerUp);
  }

  resize() {
    if (this.disposed) return;
    const width = Math.max(this.container.clientWidth, 1);
    const height = Math.max(this.container.clientHeight, 1);
    const aspect = width / height;
    this.camera.aspect = aspect;
    // Widen FOV slightly on narrow/square viewports so all 8 files + labels stay framed.
    this.camera.fov = aspect < 1.15 ? 46 : aspect < 1.4 ? 40 : 35;
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(width, height);
  }

  setFlipped(flipped) {
    if (this.flipped === flipped) return;
    this.flipped = flipped;
    const zSign = flipped ? -1 : 1;
    const dist = Math.hypot(this.camera.position.x, this.camera.position.z);
    const r = Math.max(10.8, Math.min(14.5, dist));
    this.cameraGoal = new THREE.Vector3(0, this.camera.position.y, zSign * r);
  }

  syncState({ board, selectedSq, lastMove, legalTargets, inCheckSq }) {
    this.checkSq = inCheckSq;

    // Detect single-piece glide move for smooth arc animation
    let animateFrom = -1;
    let animateTo = -1;
    if (lastMove && lastMove.length >= 4) {
      const f = lastMove.charCodeAt(0) - 97 + (lastMove.charCodeAt(1) - 49) * 8;
      const t = lastMove.charCodeAt(2) - 97 + (lastMove.charCodeAt(3) - 49) * 8;
      if (this.lastBoard[f] && board[t] && this.lastBoard[f] !== board[f]) {
        animateFrom = f;
        animateTo = t;
      }
    }

    // Clear active piece meshes and rebuild deterministically for exact board parity
    this.animations = [];
    for (const grp of this.pieceGroups.values()) {
      this.piecesRoot.remove(grp);
    }
    this.pieceGroups.clear();

    for (let sq = 0; sq < 64; sq += 1) {
      const ch = board[sq];
      if (!ch) continue;
      const grp = this.#createPieceMesh(ch);
      grp.userData.sq = sq;
      const dst = sqToWorld(sq);
      if (sq === animateTo && animateFrom >= 0) {
        const src = sqToWorld(animateFrom);
        grp.position.set(src.x, BOARD_TOP_Y, src.z);
        this.animations.push({
          obj: grp,
          from: new THREE.Vector3(src.x, BOARD_TOP_Y, src.z),
          to: new THREE.Vector3(dst.x, BOARD_TOP_Y, dst.z),
          elapsed: 0,
          duration: 0.22,
        });
      } else {
        grp.position.set(dst.x, BOARD_TOP_Y, dst.z);
      }
      this.piecesRoot.add(grp);
      this.pieceGroups.set(sq, grp);
    }
    this.lastBoard = board.slice();

    // Update square highlights
    const lastFrom = lastMove ? lastMove.charCodeAt(0) - 97 + (lastMove.charCodeAt(1) - 49) * 8 : -1;
    const lastTo = lastMove ? lastMove.charCodeAt(2) - 97 + (lastMove.charCodeAt(3) - 49) * 8 : -1;
    for (let sq = 0; sq < 64; sq += 1) {
      const ov = this.overlayMeshes.get(sq);
      ov.sel.visible = sq === selectedSq;
      ov.last.visible = sq === lastFrom || sq === lastTo;
      ov.check.visible = sq === inCheckSq;
      if (legalTargets && legalTargets.has(sq)) {
        const isCap = board[sq] !== null;
        ov.legalC.visible = isCap;
        ov.legalQ.visible = !isCap;
      } else {
        ov.legalC.visible = false;
        ov.legalQ.visible = false;
      }
    }
  }

  #animate() {
    if (this.disposed) return;
    this.timer.update();
    const dt = Math.min(this.timer.getDelta(), 0.05);

    if (this.cameraGoal) {
      this.camera.position.lerp(this.cameraGoal, 1 - Math.exp(-8 * dt));
      if (this.camera.position.distanceTo(this.cameraGoal) < 0.04) {
        this.cameraGoal = null;
      }
    }

    for (let i = this.animations.length - 1; i >= 0; i -= 1) {
      const a = this.animations[i];
      a.elapsed += dt;
      const t = Math.min(1, a.elapsed / a.duration);
      const ease = 1 - Math.pow(1 - t, 3);
      a.obj.position.lerpVectors(a.from, a.to, ease);
      a.obj.position.y = BOARD_TOP_Y + Math.sin(t * Math.PI) * 0.45;
      if (t >= 1) {
        a.obj.position.copy(a.to);
        this.animations.splice(i, 1);
      }
    }

    if (this.checkSq >= 0) {
      const pulse = 0.55 + 0.35 * Math.sin(performance.now() * 0.008);
      this.materials.checkRing.opacity = pulse;
    }

    this.controls.update(dt);
    this.renderer.render(this.scene, this.camera);
  }

  setArrows(arrows) {
    // Dispose previous arrow geometries/materials to avoid GPU leaks across depth updates.
    while (this.arrowsRoot.children.length > 0) {
      const child = this.arrowsRoot.children.pop();
      child.traverse((node) => {
        if (node.geometry) node.geometry.dispose();
        if (node.material) node.material.dispose();
      });
    }
    if (!arrows || arrows.length === 0) return;

    const headLen = 0.28;
    const headHalfW = 0.16;

    // Draw lower ranks first so #1 / hovered arrow sits cleanly on top.
    const sorted = arrows.slice().sort((a, b) => (b.highlight ? -1 : a.highlight ? 1 : b.rank - a.rank));
    for (const item of sorted) {
      if (!item || typeof item.from !== "number" || typeof item.to !== "number") continue;
      const src = sqToWorld(item.from);
      const dst = sqToWorld(item.to);
      const dx = dst.x - src.x;
      const dz = dst.z - src.z;
      const len = Math.hypot(dx, dz);
      if (len < 0.1) continue;

      const shaftLen = Math.max(0.1, len - headLen);
      const shaftW = item.highlight ? 0.14 : item.rank === 0 ? 0.115 : 0.085;
      const opacity = item.highlight ? 0.94 : item.rank === 0 ? 0.84 : Math.max(0.32, 0.64 - item.rank * 0.08);
      const y = 0.032 + (item.highlight ? 0.015 : (5 - Math.min(item.rank, 5)) * 0.002);

      const mat = new THREE.MeshBasicMaterial({
        color: new THREE.Color(item.color),
        transparent: true,
        opacity,
        depthWrite: false,
      });

      const group = new THREE.Group();
      group.position.set(src.x, y, src.z);
      group.rotation.y = -Math.atan2(dz, dx);

      const shaft = new THREE.Mesh(new THREE.PlaneGeometry(shaftLen, shaftW), mat);
      shaft.rotation.x = -Math.PI / 2;
      shaft.position.set(shaftLen * 0.5, 0, 0);
      group.add(shaft);

      const shape = new THREE.Shape();
      shape.moveTo(shaftLen, -headHalfW * (item.highlight ? 1.15 : 1));
      shape.lineTo(len, 0);
      shape.lineTo(shaftLen, headHalfW * (item.highlight ? 1.15 : 1));
      shape.closePath();
      const head = new THREE.Mesh(new THREE.ShapeGeometry(shape), mat);
      head.rotation.x = Math.PI / 2;
      group.add(head);

      this.arrowsRoot.add(group);
    }
  }

  dispose() {
    this.setArrows([]);
    this.disposed = true;
    this.renderer.setAnimationLoop(null);
    window.removeEventListener("resize", this._onResize);
    this.renderer.domElement.removeEventListener("pointerdown", this._onPointerDown);
    this.renderer.domElement.removeEventListener("pointerup", this._onPointerUp);
    this.controls.dispose();
    for (const g of Object.values(this.geoms)) g.dispose();
    for (const m of Object.values(this.materials)) m.dispose();
    for (const t of this.textures) t.dispose();
    this.renderer.dispose();
    this.renderer.domElement.remove();
  }
}
