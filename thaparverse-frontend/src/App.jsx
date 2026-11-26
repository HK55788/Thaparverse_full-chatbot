import { useEffect, useRef, useState, useCallback } from "react";
import * as THREE from "three";

const API_URL = (import.meta.env.VITE_API_URL || "http://localhost:8000").replace(/\/$/, "");

async function apiRequest(path, body) {
  const response = await fetch(`${API_URL}${path}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });

  let payload;
  try {
    payload = await response.json();
  } catch {
    payload = { detail: "The backend returned an invalid response." };
  }
  if (!response.ok) {
    throw new Error(payload.detail || `Request failed (${response.status})`);
  }
  return payload;
}

// ---------------------------------------------------------------------------
// CAMPUS GEOMETRY — the backend supplies searchable metadata, while the
// prototype keeps the local geometry needed to render the 3D campus.
// ---------------------------------------------------------------------------
const LOCATIONS = [
  {
    id: "academic-block",
    name: "Academic Block",
    type: "Department",
    color: "#B4472E",
    // footprint = a 2D polygon (x, z) traced from a satellite image.
    // This is the "trace footprints, then extrude" technique — an L-shape here
    // to prove it isn't limited to plain rectangles.
    footprint: [
      [-6, -4], [6, -4], [6, 1], [1, 1], [1, 4], [-6, 4],
    ],
    height: 3.5,
    position: [-10, 0, -6],
    description:
      "Home to the Computer Science and Electronics departments. Houses lecture halls, faculty offices, and three research labs.",
    labs: ["AI & Data Science Lab", "Embedded Systems Lab", "Networks Lab"],
  },
  {
    id: "hostel-c",
    name: "Hostel C",
    type: "Hostel",
    color: "#5B7C99",
    footprint: [[-3, -5], [3, -5], [3, 5], [-3, 5]],
    height: 5,
    position: [8, 0, -6],
    description:
      "Boys' hostel, 4 floors, 220 rooms. Closest hostel to the main food court and sports ground.",
    labs: [],
  },
  {
    id: "food-court",
    name: "Food Court",
    type: "Shop",
    color: "#D9A441",
    footprint: [[-3, -2], [3, -2], [3, 2], [-3, 2]],
    height: 1.5,
    position: [8, 0, 4],
    description:
      "Ground-floor food court with 5 stalls. Popular for quick bites between classes.",
    menu: ["Maggi & noodles counter", "South Indian tiffin", "Juice & shakes"],
  },
  {
    id: "sports-ground",
    name: "Sports Ground",
    type: "Ground",
    color: "#5C8A5C",
    footprint: [[-8, -6], [8, -6], [8, 6], [-8, 6]],
    height: 0.15,
    position: [-2, 0, 12],
    description:
      "Main sports ground with a running track, football field, and cricket nets. Hosts Saturnalia's outdoor events.",
    labs: [],
  },
];

// Build a THREE.Shape from a flat footprint, extrude it to a given height,
// and return a mesh whose userData links it back to the location record.
function buildLocationMesh(loc) {
  const shape = new THREE.Shape();
  loc.footprint.forEach(([x, z], i) => {
    if (i === 0) shape.moveTo(x, z);
    else shape.lineTo(x, z);
  });
  shape.closePath();

  const geometry = new THREE.ExtrudeGeometry(shape, {
    depth: loc.height,
    bevelEnabled: false,
  });
  // ExtrudeGeometry extrudes along Z by default — rotate so it extrudes upward (Y).
  geometry.rotateX(-Math.PI / 2);

  const material = new THREE.MeshStandardMaterial({
    color: loc.color,
    roughness: 0.6,
    metalness: 0.05,
    emissive: new THREE.Color(loc.color),
    emissiveIntensity: 0,
  });

  const mesh = new THREE.Mesh(geometry, material);
  mesh.position.set(...loc.position);
  mesh.castShadow = true;
  mesh.receiveShadow = true;
  mesh.userData.locationId = loc.id;
  return mesh;
}

const SECTION_HEADING_RE = /^(ANSWER|STEPS|DEADLINE|NOTE)\s*:?\s*$/;

function parseStructuredAnswer(text) {
  if (!text) return null;
  const lines = text.split("\n");
  const sections = [];
  let current = null;

  for (const line of lines) {
    const match = line.trim().match(SECTION_HEADING_RE);
    if (match) {
      if (current) sections.push(current);
      current = { label: match[1], lines: [] };
    } else if (current) {
      current.lines.push(line);
    }
  }
  if (current) sections.push(current);
  if (sections.length === 0) return null;

  return sections
    .map((sec) => ({ label: sec.label, body: sec.lines.join("\n").trim() }))
    .filter((sec) => sec.body);
}

function isValidUrl(url) {
  return typeof url === "string" && /^https?:\/\//i.test(url.trim());
}

function isRealContactValue(value) {
  if (!value || typeof value !== "string") return false;
  const trimmed = value.trim();
  return trimmed.length > 0 && trimmed.toUpperCase() !== "TODO";
}

function AssistantMessageCard({ message, onSelectLocationByName }) {
  const sections = message.role === "assistant" ? parseStructuredAnswer(message.text) : null;
  const showLowConfidence = message.confidence === "low";
  const showUngrounded =
    message.role === "assistant" &&
    message.grounded === false &&
    Array.isArray(message.sources) &&
    message.sources.length > 0;
  const escalation = message.escalation;

  if (message.role === "user") {
    return (
      <div className="text-right">
        <div className="inline-block max-w-[90%] rounded-md bg-[#33404b] px-2.5 py-2 text-xs leading-relaxed text-[#F4EBD9]">
          {message.text}
        </div>
      </div>
    );
  }

  return (
    <div className="text-left">
      <div className="inline-block w-full max-w-[98%] rounded-md border border-[#303742] bg-[#252b33] px-3 py-2.5 text-xs leading-relaxed text-[#D0D5DC]">
        {/* Status pills */}
        {(message.confidence || message.cached || message.latencyMs != null) && (
          <div className="mb-1.5 flex flex-wrap items-center gap-1.5 text-[10px]">
            {message.confidence && (
              <span
                className={`rounded px-1.5 py-0.5 font-semibold uppercase tracking-wide ${
                  message.confidence === "high"
                    ? "bg-[#233a2c] text-[#8EE0A6]"
                    : message.confidence === "low"
                      ? "bg-[#3d3018] text-[#F2C97D]"
                      : "bg-[#3a2626] text-[#F29D8F]"
                }`}
              >
                {message.confidence.replace("_", " ")}
              </span>
            )}
            {message.cached && (
              <span className="rounded bg-[#223240] px-1.5 py-0.5 uppercase tracking-wide text-[#8EC5F2]">
                Cached
              </span>
            )}
            {message.latencyMs != null && (
              <span className="text-[#8A9088]">{message.latencyMs} ms</span>
            )}
          </div>
        )}

        {/* Verification banners */}
        {showLowConfidence && (
          <div className="mb-2 rounded border border-[#D9A441]/40 bg-[#D9A441]/10 px-2 py-1.5 text-[11px] text-[#F2C97D]">
            Loose document match — verify this against the linked sources or office below.
          </div>
        )}
        {showUngrounded && (
          <div className="mb-2 rounded border border-[#E07A5F]/40 bg-[#E07A5F]/10 px-2 py-1.5 text-[11px] text-[#F2A696]">
            Answer could not be directly traced to an inline citation — double-check sources.
          </div>
        )}

        {/* Structured or plain body */}
        {sections ? (
          <div className="space-y-2">
            {sections.map((sec, idx) => (
              <div
                key={`${sec.label}-${idx}`}
                className={
                  sec.label === "DEADLINE"
                    ? "rounded border border-[#D9A441]/35 bg-[#D9A441]/10 px-2 py-1.5"
                    : sec.label === "NOTE"
                      ? "rounded border border-[#5B7C99]/35 bg-[#1b222a] px-2 py-1.5 text-[#B8C4D0]"
                      : ""
                }
              >
                {sec.label !== "ANSWER" && (
                  <div className="mb-0.5 text-[10px] font-semibold uppercase tracking-[0.12em] text-[#D9A441]">
                    {sec.label}
                  </div>
                )}
                <div className="whitespace-pre-wrap text-[#E6E2D8]">{sec.body}</div>
              </div>
            ))}
          </div>
        ) : (
          <div className="whitespace-pre-wrap text-[#E6E2D8]">{message.text}</div>
        )}

        {/* Clickable sources */}
        {Array.isArray(message.sources) && message.sources.length > 0 && (
          <div className="mt-2.5 border-t border-[#323944] pt-2">
            <div className="mb-1 text-[10px] font-semibold uppercase tracking-[0.12em] text-[#8A9088]">
              Sources
            </div>
            <div className="flex flex-wrap gap-1.5">
              {message.sources.map((source, idx) => {
                if (typeof source === "string") {
                  return (
                    <button
                      key={`${source}-${idx}`}
                      type="button"
                      onClick={() => onSelectLocationByName?.(source)}
                      className="rounded border border-[#3b424c] bg-[#1c2027] px-2 py-0.5 text-[10px] text-[#D9A441] hover:border-[#D9A441]"
                    >
                      {source}
                    </button>
                  );
                }
                const label = `[S${source.n || idx + 1}] ${source.title || source.source_file || "Document"}`;
                const metaParts = [
                  source.section ? source.section : null,
                  source.page ? `p.${source.page}` : null,
                ].filter(Boolean);
                const chipBody = (
                  <>
                    <span className="font-medium text-[#F4EBD9]">{label}</span>
                    {metaParts.length > 0 && (
                      <span className="ml-1 text-[#8A9088]">· {metaParts.join(" · ")}</span>
                    )}
                    {source.expired && (
                      <span className="ml-1.5 rounded bg-[#4a2323] px-1 py-0.2 text-[9px] font-semibold uppercase text-[#F29D8F]">
                        Expired
                      </span>
                    )}
                    {isValidUrl(source.source_url) && (
                      <span className="ml-1 text-[#D9A441]" aria-hidden="true">
                        ↗
                      </span>
                    )}
                  </>
                );
                return isValidUrl(source.source_url) ? (
                  <a
                    key={`${label}-${idx}`}
                    href={source.source_url}
                    target="_blank"
                    rel="noopener noreferrer"
                    className="inline-flex flex-wrap items-center rounded border border-[#3b424c] bg-[#1c2027] px-2 py-1 text-[10px] leading-tight transition-colors hover:border-[#D9A441]"
                  >
                    {chipBody}
                  </a>
                ) : (
                  <span
                    key={`${label}-${idx}`}
                    className="inline-flex flex-wrap items-center rounded border border-[#323944] bg-[#1c2027] px-2 py-1 text-[10px] leading-tight"
                  >
                    {chipBody}
                  </span>
                );
              })}
            </div>
          </div>
        )}

        {/* Escalation office card */}
        {escalation?.office && (
          <div className="mt-2 border-t border-[#323944] pt-2 text-[10px] text-[#9BA3AC]">
            <span className="font-semibold text-[#B8BEC4]">Contact: </span>
            <span>{escalation.office}</span>
            {isRealContactValue(escalation.location) && (
              <span> · {escalation.location}</span>
            )}
            {isRealContactValue(escalation.email) && (
              <span>
                {" · "}
                {escalation.email.includes("@") ? (
                  <a
                    href={`mailto:${escalation.email.trim()}`}
                    className="text-[#D9A441] underline-offset-2 hover:underline"
                  >
                    {escalation.email.trim()}
                  </a>
                ) : (
                  escalation.email
                )}
              </span>
            )}
          </div>
        )}
      </div>
    </div>
  );
}

export default function ThaparVersePrototype() {
  const mountRef = useRef(null);
  const messagesEndRef = useRef(null);
  const stateRef = useRef({}); // holds three.js objects that don't need React re-renders
  const [selected, setSelected] = useState(null);
  const [hoveredId, setHoveredId] = useState(null);
  const [searchQuery, setSearchQuery] = useState("");
  const [searchResults, setSearchResults] = useState([]);
  const [searchLoading, setSearchLoading] = useState(false);
  const [searchError, setSearchError] = useState("");
  const [assistantMode, setAssistantMode] = useState("ask");
  const [assistantInput, setAssistantInput] = useState("");
  const [assistantMessages, setAssistantMessages] = useState([]);
  const [assistantLoading, setAssistantLoading] = useState(false);
  const [assistantError, setAssistantError] = useState("");

  const selectBackendLocation = useCallback((result) => {
    const local = LOCATIONS.find((location) => location.id === result.id);
    const extra = result.extra || {};
    const selectedLocation = {
      ...(local || {}),
      ...result,
      color: local?.color || "#D9A441",
      footprint: local?.footprint || [],
      position: local?.position || [0, 0, 0],
      height: local?.height || 0,
      labs: extra.labs || local?.labs || [],
      menu: extra.menu || local?.menu || [],
    };
    setSelected(selectedLocation);
    if (local) stateRef.current.flyToLocation?.(selectedLocation);
  }, []);

  const runSearch = useCallback(async (event) => {
    event?.preventDefault();
    const query = searchQuery.trim();
    if (!query) return;

    setSearchLoading(true);
    setSearchError("");
    try {
      const payload = await apiRequest("/search", { query, top_k: 5 });
      setSearchResults(payload.results || []);
      if (payload.results?.length) {
        selectBackendLocation(payload.results[0]);
      } else {
        setSearchError("No matching campus location was found.");
      }
    } catch (error) {
      setSearchResults([]);
      setSearchError(error.message || "Search is unavailable.");
    } finally {
      setSearchLoading(false);
    }
  }, [searchQuery, selectBackendLocation]);

  const selectLocationByName = useCallback((name) => {
    const local = LOCATIONS.find(
      (location) => location.name.toLowerCase() === String(name || "").toLowerCase()
    );
    if (local) {
      setSelected(local);
      stateRef.current.flyToLocation?.(local);
    }
  }, []);

  const sendAssistantMessage = useCallback(async (event) => {
    event?.preventDefault();
    const message = assistantInput.trim();
    if (!message || assistantLoading) return;

    const history = assistantMessages
      .filter((item) => item.mode === assistantMode)
      .slice(-6)
      .map((item) => ({ role: item.role, text: item.text }));

    setAssistantMessages((current) => [
      ...current,
      { role: "user", mode: assistantMode, text: message },
    ]);
    setAssistantInput("");
    setAssistantLoading(true);
    setAssistantError("");
    try {
      const endpoint = assistantMode === "ask" ? "/ask" : "/chat";
      const payload = await apiRequest(
        endpoint,
        assistantMode === "ask"
          ? { question: message, history }
          : { message, history }
      );
      setAssistantMessages((current) => [
        ...current,
        {
          role: "assistant",
          mode: assistantMode,
          text: payload.answer || "The assistant did not return an answer.",
          sources: payload.sources || [],
          confidence: payload.confidence,
          grounded: payload.grounded,
          escalation: payload.escalation,
          cached: payload.cached,
          latencyMs: payload.latency_ms,
        },
      ]);
    } catch (error) {
      setAssistantError(error.message || "The assistant is unavailable.");
    } finally {
      setAssistantLoading(false);
    }
  }, [assistantInput, assistantLoading, assistantMessages, assistantMode]);

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [assistantMessages, assistantLoading]);

  useEffect(() => {
    const mount = mountRef.current;
    const width = mount.clientWidth;
    const height = mount.clientHeight;

    // --- Scene / camera / renderer -----------------------------------
    const scene = new THREE.Scene();
    scene.background = new THREE.Color("#14171c");
    scene.fog = new THREE.Fog("#14171c", 35, 70);

    const camera = new THREE.PerspectiveCamera(45, width / height, 0.1, 200);

    const renderer = new THREE.WebGLRenderer({ antialias: true });
    renderer.setSize(width, height);
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.shadowMap.enabled = true;
    mount.appendChild(renderer.domElement);

    // --- Lighting ------------------------------------------------------
    const hemi = new THREE.HemisphereLight("#5B7C99", "#14171c", 0.6);
    scene.add(hemi);
    const sun = new THREE.DirectionalLight("#F4EBD9", 1.1);
    sun.position.set(20, 30, 10);
    sun.castShadow = true;
    sun.shadow.mapSize.set(2048, 2048);
    sun.shadow.camera.left = -40;
    sun.shadow.camera.right = 40;
    sun.shadow.camera.top = 40;
    sun.shadow.camera.bottom = -40;
    scene.add(sun);

    // --- Ground plane (stylized grid, like a campus map) ---------------
    const groundGeo = new THREE.PlaneGeometry(80, 80);
    const groundMat = new THREE.MeshStandardMaterial({
      color: "#232922",
      roughness: 1,
    });
    const ground = new THREE.Mesh(groundGeo, groundMat);
    ground.rotation.x = -Math.PI / 2;
    ground.receiveShadow = true;
    scene.add(ground);

    const grid = new THREE.GridHelper(80, 40, "#3a4038", "#2a2f28");
    grid.position.y = 0.01;
    scene.add(grid);

    // --- Buildings -------------------------------------------------------
    const meshes = LOCATIONS.map(buildLocationMesh);
    meshes.forEach((m) => scene.add(m));

    // --- Manual orbit controls (three r128 build has no OrbitControls) --
    let radius = 32;
    let theta = Math.PI / 4; // horizontal angle
    let phi = Math.PI / 3.2; // vertical angle
    const target = new THREE.Vector3(0, 0, 2);

    function updateCamera() {
      camera.position.set(
        target.x + radius * Math.sin(phi) * Math.sin(theta),
        target.y + radius * Math.cos(phi),
        target.z + radius * Math.sin(phi) * Math.cos(theta)
      );
      camera.lookAt(target);
    }

    function flyToLocation(location) {
      if (!location?.position) return;
      target.set(location.position[0], 0, location.position[2]);
      radius = location.id === "sports-ground" ? 25 : 18;
      updateCamera();
    }
    updateCamera();

    let isDragging = false;
    let lastX = 0;
    let lastY = 0;

    function onPointerDown(e) {
      isDragging = true;
      lastX = e.clientX;
      lastY = e.clientY;
    }
    function onPointerUp() {
      isDragging = false;
    }
    function onPointerMove(e) {
      if (!isDragging) return;
      const dx = e.clientX - lastX;
      const dy = e.clientY - lastY;
      lastX = e.clientX;
      lastY = e.clientY;
      theta -= dx * 0.006;
      phi = Math.min(Math.max(phi - dy * 0.006, 0.35), 1.4);
      updateCamera();
    }
    function onWheel(e) {
      e.preventDefault();
      radius = Math.min(Math.max(radius + e.deltaY * 0.02, 12), 55);
      updateCamera();
    }

    renderer.domElement.addEventListener("pointerdown", onPointerDown);
    window.addEventListener("pointerup", onPointerUp);
    window.addEventListener("pointermove", onPointerMove);
    renderer.domElement.addEventListener("wheel", onWheel, { passive: false });

    // --- Raycasting for click + hover -----------------------------------
    const raycaster = new THREE.Raycaster();
    const pointer = new THREE.Vector2();

    function getIntersect(e) {
      const rect = renderer.domElement.getBoundingClientRect();
      pointer.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
      pointer.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;
      raycaster.setFromCamera(pointer, camera);
      const hits = raycaster.intersectObjects(meshes);
      return hits.length > 0 ? hits[0].object : null;
    }

    function onClick(e) {
      if (Math.abs(e.clientX - lastX) > 4) return; // ignore drags
      const hit = getIntersect(e);
      if (hit) {
        const loc = LOCATIONS.find((l) => l.id === hit.userData.locationId);
        setSelected(loc);
      } else {
        setSelected(null);
      }
    }

    function onHover(e) {
      const hit = getIntersect(e);
      setHoveredId(hit ? hit.userData.locationId : null);
      renderer.domElement.style.cursor = hit ? "pointer" : "grab";
    }

    renderer.domElement.addEventListener("click", onClick);
    renderer.domElement.addEventListener("mousemove", onHover);

    // --- Render loop -------------------------------------------------------
    let frameId;
    function animate() {
      frameId = requestAnimationFrame(animate);
      // gentle emissive pulse on the hovered/selected building
      meshes.forEach((m) => {
        const isActive =
          m.userData.locationId === stateRef.current.hoveredId ||
          m.userData.locationId === stateRef.current.selectedId;
        const target = isActive ? 0.55 : 0;
        m.material.emissiveIntensity +=
          (target - m.material.emissiveIntensity) * 0.15;
      });
      renderer.render(scene, camera);
    }
    animate();

    function onResize() {
      const w = mount.clientWidth;
      const h = mount.clientHeight;
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      renderer.setSize(w, h);
    }
    window.addEventListener("resize", onResize);

    stateRef.current.setHoveredId = setHoveredId;
    stateRef.current.flyToLocation = flyToLocation;

    return () => {
      cancelAnimationFrame(frameId);
      window.removeEventListener("resize", onResize);
      window.removeEventListener("pointerup", onPointerUp);
      window.removeEventListener("pointermove", onPointerMove);
      renderer.domElement.removeEventListener("pointerdown", onPointerDown);
      renderer.domElement.removeEventListener("wheel", onWheel);
      renderer.domElement.removeEventListener("click", onClick);
      renderer.domElement.removeEventListener("mousemove", onHover);
      renderer.dispose();
      mount.removeChild(renderer.domElement);
      stateRef.current.flyToLocation = null;
    };
  }, []);

  // keep the ref in sync so the render loop (outside React) can read latest state
  useEffect(() => {
    stateRef.current.hoveredId = hoveredId;
    stateRef.current.selectedId = selected?.id ?? null;
  }, [hoveredId, selected]);

  return (
    <div className="w-full h-full min-h-[600px] relative bg-[#14171c] font-sans overflow-hidden rounded-lg">
      {/* Top bar */}
      <div className="absolute top-0 left-0 right-0 z-10 flex items-start justify-between gap-4 px-5 py-3 bg-gradient-to-b from-[#14171c] to-transparent pointer-events-none">
        <div>
          <div className="text-[#F4EBD9] text-sm tracking-[0.2em] uppercase font-semibold">
            ThaparVerse
          </div>
          <div className="text-[#8A9088] text-xs mt-0.5">
            Drag to rotate · Scroll to zoom · Click a building
          </div>
        </div>
        <div className="pointer-events-auto w-full max-w-md">
          <form onSubmit={runSearch} className="flex gap-2">
            <input
              value={searchQuery}
              onChange={(event) => setSearchQuery(event.target.value)}
              placeholder="Search campus locations…"
              className="min-w-0 flex-1 rounded-md border border-[#3b424c] bg-[#1c2027]/95 px-3 py-2 text-sm text-[#F4EBD9] outline-none placeholder:text-[#8A9088] focus:border-[#D9A441]"
              aria-label="Search campus locations"
            />
            <button
              type="submit"
              disabled={searchLoading}
              className="rounded-md bg-[#D9A441] px-3 py-2 text-sm font-semibold text-[#14171c] disabled:cursor-wait disabled:opacity-60"
            >
              {searchLoading ? "…" : "Search"}
            </button>
          </form>
          {searchError && <div className="mt-1 text-xs text-[#F29D8F]">{searchError}</div>}
          {searchResults.length > 0 && (
            <div className="mt-2 overflow-hidden rounded-md border border-[#2e333c] bg-[#1c2027]/95 shadow-xl">
              {searchResults.map((result) => (
                <button
                  key={result.id}
                  type="button"
                  onClick={() => selectBackendLocation(result)}
                  className="block w-full border-b border-[#2e333c] px-3 py-2 text-left last:border-b-0 hover:bg-[#292f38]"
                >
                  <span className="block text-sm font-medium text-[#F4EBD9]">{result.name}</span>
                  <span className="block text-xs text-[#8A9088]">{result.type}</span>
                </button>
              ))}
            </div>
          )}
        </div>
        {hoveredId && !selected && (
          <div className="text-xs text-[#D9A441] tracking-wide uppercase">
            {LOCATIONS.find((l) => l.id === hoveredId)?.name}
          </div>
        )}
      </div>

      {/* 3D canvas mount */}
      <div ref={mountRef} className="w-full h-full min-h-[600px]" />

      {/* Assistant panel */}
      <div className="absolute top-20 right-4 z-10 w-[min(26rem,calc(100%-2rem))] rounded-lg border border-[#2e333c] bg-[#1c2027]/95 p-3 shadow-xl backdrop-blur">
        <div className="mb-2 flex items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <div className="text-xs font-semibold uppercase tracking-[0.15em] text-[#F4EBD9]">
              Assistant
            </div>
            {assistantMessages.length > 0 && (
              <button
                type="button"
                onClick={() => {
                  setAssistantMessages([]);
                  setAssistantError("");
                }}
                className="text-[10px] text-[#8A9088] hover:text-[#F4EBD9]"
              >
                Clear
              </button>
            )}
          </div>
          <div className="flex rounded-md border border-[#3b424c] p-0.5 text-xs">
            <button
              type="button"
              onClick={() => setAssistantMode("chat")}
              className={`rounded px-2 py-1 ${assistantMode === "chat" ? "bg-[#D9A441] text-[#14171c]" : "text-[#B8BEC4]"}`}
            >Campus</button>
            <button
              type="button"
              onClick={() => setAssistantMode("ask")}
              className={`rounded px-2 py-1 ${assistantMode === "ask" ? "bg-[#D9A441] text-[#14171c]" : "text-[#B8BEC4]"}`}
            >College docs</button>
          </div>
        </div>
        <div className="max-h-96 space-y-2.5 overflow-y-auto pr-1">
          {assistantMessages.length === 0 && (
            <p className="text-xs leading-relaxed text-[#8A9088]">
              {assistantMode === "ask"
                ? "Ask about academic rules, exams, scholarships, or hostel notices. Answers cite official Thapar documents."
                : "Ask about campus locations, facilities, and events."}
            </p>
          )}
          {assistantMessages.map((message, index) => (
            <AssistantMessageCard
              key={`${message.role}-${index}`}
              message={message}
              onSelectLocationByName={selectLocationByName}
            />
          ))}
          {assistantLoading && <div className="text-xs text-[#8A9088]">Thinking…</div>}
          <div ref={messagesEndRef} />
        </div>
        {assistantError && <div className="mt-2 text-xs text-[#F29D8F]">{assistantError}</div>}
        <form onSubmit={sendAssistantMessage} className="mt-2 flex gap-2">
          <input
            value={assistantInput}
            onChange={(event) => setAssistantInput(event.target.value)}
            placeholder={assistantMode === "ask" ? "Ask about college rules…" : "Ask about campus…"}
            className="min-w-0 flex-1 rounded-md border border-[#3b424c] bg-[#14171c] px-2.5 py-2 text-xs text-[#F4EBD9] outline-none placeholder:text-[#8A9088] focus:border-[#D9A441]"
            aria-label="Assistant question"
          />
          <button type="submit" disabled={assistantLoading} className="rounded-md bg-[#D9A441] px-3 py-2 text-xs font-semibold text-[#14171c] disabled:opacity-60">Send</button>
        </form>
      </div>

      {/* Info panel */}
      {selected && (
        <div className="absolute bottom-4 left-4 right-4 sm:right-auto sm:w-80 z-10 bg-[#1c2027]/95 backdrop-blur border border-[#2e333c] rounded-lg p-4 shadow-xl">
          <div className="flex items-start justify-between gap-2">
            <div>
              <div
                className="text-[10px] tracking-[0.15em] uppercase font-semibold mb-1"
                style={{ color: selected.color || "#D9A441" }}
              >
                {selected.type}
              </div>
              <div className="text-[#F4EBD9] text-lg font-semibold leading-tight">
                {selected.name}
              </div>
            </div>
            <button
              onClick={() => setSelected(null)}
              className="text-[#8A9088] hover:text-[#F4EBD9] text-sm px-1"
              aria-label="Close"
            >
              ✕
            </button>
          </div>
          <p className="text-[#B8BEC4] text-sm mt-2 leading-relaxed">
            {selected.description}
          </p>
          {selected.labs && selected.labs.length > 0 && (
            <div className="mt-3">
              <div className="text-[10px] tracking-[0.15em] uppercase text-[#8A9088] mb-1">
                Labs
              </div>
              <ul className="text-sm text-[#B8BEC4] space-y-0.5">
                {selected.labs.map((l) => (
                  <li key={l}>· {l}</li>
                ))}
              </ul>
            </div>
          )}
          {selected.menu && selected.menu.length > 0 && (
            <div className="mt-3">
              <div className="text-[10px] tracking-[0.15em] uppercase text-[#8A9088] mb-1">
                Menu highlights
              </div>
              <ul className="text-sm text-[#B8BEC4] space-y-0.5">
                {selected.menu.map((l) => (
                  <li key={l}>· {l}</li>
                ))}
              </ul>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
