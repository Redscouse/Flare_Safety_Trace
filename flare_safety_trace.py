#!/usr/bin/env python3
"""
Flare Safety Trace Visualiser
Live slider now starts at 5 kt (1 kt steps) to avoid low-wind artefacts
"""

import numpy as np
from scipy.integrate import solve_ivp
import requests
import folium
from folium.plugins import MeasureControl
from folium import DivIcon, Element
from datetime import datetime
import json

# ------------------------------------------------------------------
FLARE_MASS_FULL = 0.20
FLARE_MASS_RESID = 0.010
EJECTION_VEL = 30.0
CD_A_FULL = 0.008
CD_A_RESID = 0.004
G = 9.81
RHO0 = 1.225
SAFETY_FACTOR = 1.10
FILL_OPACITY = 0.28

# ------------------------------------------------------------------
def air_density(alt_m):
    return RHO0 * np.exp(-alt_m / 8500.0)

def equations(t, state, mass, cd_a, wind_vec):
    x, y, z, vx, vy, vz = state
    rho = air_density(max(z, 0))
    v_rel_x = vx - wind_vec[0]
    v_rel_y = vy - wind_vec[1]
    v_rel_z = vz
    v_rel = np.sqrt(v_rel_x**2 + v_rel_y**2 + v_rel_z**2) + 1e-6
    drag = 0.5 * rho * cd_a * v_rel
    ax = -drag * v_rel_x / mass
    ay = -drag * v_rel_y / mass
    az = -G - (drag * v_rel_z / mass)
    return [vx, vy, vz, ax, ay, az]

def get_elevation(lat, lon):
    try:
        url = f"https://api.open-elevation.com/api/v1/lookup?locations={lat},{lon}"
        r = requests.get(url, timeout=8)
        if r.status_code == 200:
            return r.json()["results"][0]["elevation"]
    except Exception:
        pass
    return 0.0

def simulate_impact(lat0, lon0, alt_agl, speed_ms, heading_deg,
                    side, wind_speed_ms, wind_dir_deg, dud=False):
    heading_rad = np.deg2rad(heading_deg)
    vac_x = speed_ms * np.sin(heading_rad)
    vac_y = speed_ms * np.cos(heading_rad)

    if side == "right":
        eje_angle = heading_rad + np.deg2rad(45)
    else:
        eje_angle = heading_rad - np.deg2rad(45)

    eje_x = EJECTION_VEL * np.sin(eje_angle)
    eje_y = EJECTION_VEL * np.cos(eje_angle)

    wind_rad = np.deg2rad(wind_dir_deg)
    wx = wind_speed_ms * np.sin(wind_rad)
    wy = wind_speed_ms * np.cos(wind_rad)
    wind_vec = [wx, wy, 0.0]

    mass = FLARE_MASS_FULL if dud else FLARE_MASS_RESID
    cd_a = CD_A_FULL if dud else CD_A_RESID

    state0 = [0.0, 0.0, alt_agl, vac_x + eje_x, vac_y + eje_y, 0.0]

    def hit_ground(t, state):
        return state[2]
    hit_ground.terminal = True
    hit_ground.direction = -1

    sol = solve_ivp(
        lambda t, s: equations(t, s, mass, cd_a, wind_vec),
        [0, 180], state0,
        events=hit_ground, rtol=1e-5, atol=1e-5
    )

    if not sol.t_events[0].size:
        return None

    x, y = sol.y[0, -1], sol.y[1, -1]
    dlat = y / 111320.0
    dlon = x / (111320.0 * np.cos(np.deg2rad(lat0)))
    return lat0 + dlat, lon0 + dlon

def haversine_m(lat1, lon1, lat2, lon2):
    R = 6371000.0
    phi1, phi2 = np.deg2rad(lat1), np.deg2rad(lat2)
    dphi = np.deg2rad(lat2 - lat1)
    dlambda = np.deg2rad(lon2 - lon1)
    a = np.sin(dphi/2)**2 + np.cos(phi1)*np.cos(phi2)*np.sin(dlambda/2)**2
    return 2 * R * np.arcsin(np.sqrt(a))

def mean_point(points):
    if not points:
        return None
    return (sum(p[0] for p in points) / len(points),
            sum(p[1] for p in points) / len(points))

def robust_max_radius(centre, points):
    """Reject extreme outliers ( > 3 × median ) before taking max"""
    if not points:
        return 0.0
    distances = np.array([haversine_m(centre[0], centre[1], p[0], p[1]) for p in points])
    median_d = np.median(distances)
    filtered = distances[distances <= median_d * 3.0]
    if len(filtered) == 0:
        return float(np.max(distances))
    return float(np.max(filtered))

# ------------------------------------------------------------------
def main():
    print("=" * 65)
    print("Flare Safety Trace")
    print("Live slider: 5 → 40 kt in 1 kt steps")
    print("=" * 65)

    while True:
        lat = float(input("\nAircraft latitude  (decimal deg): "))
        lon = float(input("Aircraft longitude (decimal deg): "))
        alt_agl = float(input("Altitude AGL (metres): "))
        speed_kts = float(input("Aircraft speed (knots) [0 for hover]: "))
        heading = float(input("Aircraft heading (degrees true): "))

        while True:
            side_in = input("Dispense side (L/R/B): ").strip().upper()
            if side_in in ["L", "R", "B"]:
                break
            print("Please enter L, R or B only.")

        print("\nMap style:  1=Clean  2=Satellite  3=Terrain")
        style = input("Choose (1/2/3): ").strip().lower()

        if style in ["1", "clean", "c"]:
            tiles, attr, style_name = "CartoDB positron", "CartoDB", "Clean"
        elif style in ["2", "satellite", "s"]:
            tiles = "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}"
            attr, style_name = "Esri", "Satellite"
        else:
            tiles = "https://{s}.tile.opentopomap.org/{z}/{x}/{y}.png"
            attr, style_name = "OpenTopoMap", "Terrain"

        print("\nCalculating trajectories …")

        speed_ms = speed_kts * 0.514444
        elev0 = get_elevation(lat, lon)
        print(f"Terrain elevation ≈ {elev0:.0f} m AMSL")

        fixed_winds = [0, 10, 20, 30, 40]
        # New slider range: 5 to 40 kt in 1 kt steps
        slider_winds = list(range(5, 41, 1))
        all_winds = sorted(set(fixed_winds + slider_winds))

        sides = ["left", "right"] if side_in == "B" else (["left"] if side_in == "L" else ["right"])
        wind_dirs = np.arange(0, 360, 30)

        results = {ws: [] for ws in all_winds}

        for ws in all_winds:
            ws_ms = ws * 0.514444
            for wdir in wind_dirs:
                for s in sides:
                    for dud in (False, True):
                        pt = simulate_impact(lat, lon, alt_agl, speed_ms, heading,
                                             s, ws_ms, wdir, dud=dud)
                        if pt:
                            results[ws].append(pt)

        envelopes = {}
        info_data = {}

        for ws, points in results.items():
            if len(points) < 5:
                continue
            centre = mean_point(points)
            max_r = robust_max_radius(centre, points)
            safe_r = max_r * SAFETY_FACTOR
            envelopes[ws] = (centre[0], centre[1], safe_r)
            info_data[ws] = {
                "radius": round(safe_r),
                "area": round(np.pi * (safe_r / 1000)**2, 3)
            }

        # -------------------- Map --------------------
        m = folium.Map(location=[lat, lon], zoom_start=13, tiles=tiles, attr=attr)

        is_heli = speed_kts < 80
        size = 40
        if is_heli:
            svg = f'''
            <svg width="{size}" height="{size}" viewBox="0 0 100 100" style="transform:rotate({heading}deg)">
                <line x1="8" y1="30" x2="92" y2="30" stroke="#111" stroke-width="5" stroke-linecap="round"/>
                <line x1="25" y1="12" x2="75" y2="48" stroke="#111" stroke-width="4" stroke-linecap="round"/>
                <line x1="75" y1="12" x2="25" y2="48" stroke="#111" stroke-width="4" stroke-linecap="round"/>
                <ellipse cx="50" cy="55" rx="14" ry="23" fill="#111"/>
                <rect x="46" y="72" width="8" height="20" fill="#111"/>
                <line x1="35" y1="90" x2="65" y2="90" stroke="#111" stroke-width="4" stroke-linecap="round"/>
            </svg>'''
        else:
            svg = f'''
            <svg width="{size}" height="{size}" viewBox="0 0 100 100" style="transform:rotate({heading}deg)">
                <rect x="46" y="10" width="8" height="72" rx="3" fill="#111"/>
                <path d="M46 10 Q50 0 54 10" fill="#111"/>
                <path d="M5 50 L95 50 L85 62 L15 62 Z" fill="#111"/>
                <rect x="20" y="52" width="8" height="14" rx="2" fill="#111"/>
                <rect x="72" y="52" width="8" height="14" rx="2" fill="#111"/>
                <path d="M36 78 L64 78 L70 90 L30 90 Z" fill="#111"/>
            </svg>'''

        folium.Marker(
            [lat, lon],
            icon=DivIcon(icon_size=(size, size), icon_anchor=(size//2, size//2), html=svg),
            popup=f"{'Helicopter' if is_heli else 'Aircraft'} • {heading:.0f}°"
        ).add_to(m)

        MeasureControl(position="topleft", primary_length_unit="meters",
                       secondary_length_unit="kilometers").add_to(m)

        colours = {0: "#1e1e1e", 10: "#00b4d8", 20: "#2d6a4f", 30: "#e76f51", 40: "#7b2cbf"}
        LIVE_COLOUR = "#64748b"

        # Fixed layers
        for ws in fixed_winds:
            if ws not in envelopes:
                continue
            cy, cx, radius = envelopes[ws]
            colour = colours[ws]

            fg_p = folium.FeatureGroup(name=f"PLOT_{ws}", show=True)
            for p in results[ws]:
                folium.CircleMarker(p, radius=2.2, color=colour,
                                    fill=True, fill_opacity=0.75).add_to(fg_p)
            folium.CircleMarker([cy, cx], radius=5, color="red", fill=True,
                                fill_opacity=1, popup=f"{ws} kt centre").add_to(fg_p)
            fg_p.add_to(m)

            fg_a = folium.FeatureGroup(name=f"AREA_{ws}", show=True)
            folium.Circle(location=[cy, cx], radius=radius, color=colour, weight=2.5,
                          fill=True, fill_color=colour, fill_opacity=FILL_OPACITY,
                          popup=f"{ws} kt • R={radius:.0f} m").add_to(fg_a)
            fg_a.add_to(m)

        # Live slider layers (5–40 kt)
        for ws in slider_winds:
            if ws not in envelopes:
                continue
            cy, cx, radius = envelopes[ws]

            fg_p = folium.FeatureGroup(name=f"LIVE_PLOT_{ws}", show=False)
            for p in results[ws]:
                folium.CircleMarker(p, radius=2.0, color=LIVE_COLOUR,
                                    fill=True, fill_opacity=0.7).add_to(fg_p)
            fg_p.add_to(m)

            fg_a = folium.FeatureGroup(name=f"LIVE_AREA_{ws}", show=False)
            folium.Circle(location=[cy, cx], radius=radius, color=LIVE_COLOUR, weight=2.5,
                          fill=True, fill_color=LIVE_COLOUR, fill_opacity=0.22,
                          popup=f"Live {ws} kt • R={radius:.0f} m").add_to(fg_a)
            fg_a.add_to(m)

        folium.LayerControl(collapsed=True).add_to(m)

        # Control panel – slider starts at 5
        info_json = json.dumps(info_data)

        control_html = f"""
        <div id="fs-control" style="
            position:fixed; top:14px; right:14px; z-index:2000;
            background:#f8fafc; border-radius:14px; padding:14px 16px;
            box-shadow:0 6px 20px rgba(0,0,0,.22);
            font-family:'Segoe UI',system-ui,sans-serif; user-select:none; width:260px;">

            <div style="font-size:11px;font-weight:700;color:#64748b;margin-bottom:8px;">FIXED WINDSPEEDS</div>
            <div style="display:flex;gap:6px;margin-bottom:14px;">
                <button class="ws-btn active" data-ws="0"  style="background:#1e1e1e;color:#fff;">0</button>
                <button class="ws-btn active" data-ws="10" style="background:#00b4d8;color:#111;">10</button>
                <button class="ws-btn active" data-ws="20" style="background:#2d6a4f;color:#fff;">20</button>
                <button class="ws-btn active" data-ws="30" style="background:#e76f51;color:#111;">30</button>
                <button class="ws-btn active" data-ws="40" style="background:#7b2cbf;color:#fff;">40</button>
            </div>

            <div style="font-size:11px;font-weight:700;color:#64748b;margin-bottom:6px;">LIVE WINDSPEED SLIDER</div>
            <input type="range" id="windSlider" min="5" max="40" step="1" value="5"
                   style="width:100%;accent-color:#64748b;">
            <div style="text-align:center;font-size:13px;font-weight:600;color:#334155;margin:6px 0 14px;">
                <span id="sliderValue">5</span> kt <span style="color:#94a3b8;font-weight:400;">(grey)</span>
            </div>

            <div style="font-size:11px;font-weight:700;color:#64748b;margin-bottom:8px;">DISPLAY MODE</div>
            <div style="display:flex;gap:6px;margin-bottom:8px;">
                <button class="mode-btn" data-mode="plot">Plot</button>
                <button class="mode-btn" data-mode="area">Area</button>
                <button class="mode-btn active" data-mode="both">Both</button>
            </div>
            <button class="info-btn" id="infoBtn">Info</button>
        </div>

        <div id="info-panel" style="
            display:none; position:fixed; bottom:60px; left:14px; z-index:2000;
            background:rgba(15,23,42,0.95); color:#e2e8f0;
            border-radius:12px; padding:14px 18px;
            box-shadow:0 8px 24px rgba(0,0,0,.35);
            font-family:'Segoe UI',system-ui,sans-serif; min-width:230px; border-left:5px solid #38bdf8;">
            <div style="font-size:13px;font-weight:700;color:#38bdf8;margin-bottom:10px;">FLARE IMPACT DATA (+10%)</div>
            <div id="info-content" style="font-size:13px;line-height:1.55;"></div>
        </div>

        <style>
            .ws-btn{{width:40px;height:32px;border:none;border-radius:8px;font-size:13px;font-weight:700;cursor:pointer;opacity:0.38;transition:all .15s}}
            .ws-btn.active{{opacity:1;transform:scale(1.08);box-shadow:0 0 0 2.5px #0f172a}}
            .mode-btn{{flex:1;border:2px solid #94a3b8;background:#fff;border-radius:8px;padding:7px 4px;font-size:13px;font-weight:600;cursor:pointer;color:#334155}}
            .mode-btn.active{{border-color:#e11d48;background:#fff1f2;color:#e11d48}}
            .info-btn{{width:100%;border:2px solid #94a3b8;background:#fff;border-radius:8px;padding:7px;font-size:13px;font-weight:600;cursor:pointer;color:#334155}}
            .info-btn.active{{border-color:#0ea5e9;background:#f0f9ff;color:#0284c7}}
        </style>

        <script>
        const infoData = {info_json};
        let activeWinds = new Set([0,10,20,30,40]);
        let currentMode = "both";
        let infoOn = false;
        let liveWind = 5;          // starts at 5

        function updateLayers() {{
            document.querySelectorAll('.leaflet-control-layers-overlays label').forEach(label => {{
                const text = label.textContent.trim();
                const cb = label.querySelector('input[type=checkbox]');
                if (!cb) return;
                let show = false;
                for (const ws of activeWinds) {{
                    if (text.includes("PLOT_"+ws) && !text.includes("LIVE_") && (currentMode==="plot"||currentMode==="both")) show = true;
                    if (text.includes("AREA_"+ws) && !text.includes("LIVE_") && (currentMode==="area"||currentMode==="both")) show = true;
                }}
                if (liveWind >= 5) {{
                    if (text.includes("LIVE_PLOT_"+liveWind) && (currentMode==="plot"||currentMode==="both")) show = true;
                    if (text.includes("LIVE_AREA_"+liveWind) && (currentMode==="area"||currentMode==="both")) show = true;
                }}
                if (cb.checked !== show) cb.click();
            }});
            updateInfoPanel();
        }}

        function updateInfoPanel() {{
            const panel = document.getElementById("info-panel");
            const content = document.getElementById("info-content");
            if (!infoOn) {{ panel.style.display = "none"; return; }}
            panel.style.display = "block";
            let html = "";
            [...activeWinds].sort((a,b)=>a-b).forEach(ws => {{
                const d = infoData[ws];
                if (d) html += `<div style="margin-bottom:7px;padding-bottom:5px;border-bottom:1px solid #334155;">
                    <span style="color:#38bdf8;font-weight:600;">${{ws}} kt</span><br>
                    Max radius: <b>${{d.radius}} m</b><br>
                    Area: <b>${{d.area}} km²</b></div>`;
            }});
            if (liveWind >= 5 && infoData[liveWind]) {{
                const d = infoData[liveWind];
                html += `<div style="margin-top:8px;padding-top:6px;border-top:2px solid #64748b;">
                    <span style="color:#94a3b8;font-weight:600;">Live ${{liveWind}} kt</span><br>
                    Max radius: <b>${{d.radius}} m</b><br>
                    Area: <b>${{d.area}} km²</b></div>`;
            }}
            content.innerHTML = html || "<div style='color:#94a3b8;'>No data</div>";
        }}

        document.addEventListener("DOMContentLoaded", () => {{
            setTimeout(() => {{
                document.querySelectorAll(".ws-btn").forEach(btn => {{
                    btn.onclick = () => {{
                        const ws = +btn.dataset.ws;
                        if (activeWinds.has(ws)) {{ activeWinds.delete(ws); btn.classList.remove("active"); }}
                        else {{ activeWinds.add(ws); btn.classList.add("active"); }}
                        updateLayers();
                    }};
                }});
                document.querySelectorAll(".mode-btn").forEach(btn => {{
                    btn.onclick = () => {{
                        document.querySelectorAll(".mode-btn").forEach(b => b.classList.remove("active"));
                        btn.classList.add("active");
                        currentMode = btn.dataset.mode;
                        updateLayers();
                    }};
                }});
                document.getElementById("infoBtn").onclick = function() {{
                    infoOn = !infoOn;
                    this.classList.toggle("active", infoOn);
                    this.textContent = infoOn ? "Info ✓" : "Info";
                    updateInfoPanel();
                }};
                const slider = document.getElementById("windSlider");
                slider.oninput = () => {{
                    liveWind = +slider.value;
                    document.getElementById("sliderValue").textContent = liveWind;
                    updateLayers();
                }};
                updateLayers();
            }}, 900);
        }});
        </script>
        """
        m.get_root().html.add_child(Element(control_html))

        # Bottom bar
        side_full = {"L": "Left", "R": "Right", "B": "Both"}[side_in]
        ac_type = "Helicopter" if speed_kts < 80 else "Fixed-wing"

        bottom = f"""
        <div style="position:fixed;bottom:0;left:0;width:100%;z-index:9999;
                    background:linear-gradient(90deg,#0f172a,#1e293b);color:#e2e8f0;
                    font-family:'Segoe UI',system-ui,sans-serif;font-size:13px;
                    padding:9px 20px;display:flex;flex-wrap:wrap;gap:18px;align-items:center;
                    border-top:3px solid #38bdf8;">
            <div style="font-weight:700;color:#38bdf8;">FLARE SAFETY TRACE</div>
            <div><span style="color:#94a3b8;">Lat</span> {lat:.5f}</div>
            <div><span style="color:#94a3b8;">Lon</span> {lon:.5f}</div>
            <div><span style="color:#94a3b8;">Alt</span> {alt_agl:.0f} m</div>
            <div><span style="color:#94a3b8;">Speed</span> {speed_kts:.0f} kt</div>
            <div><span style="color:#94a3b8;">Hdg</span> {heading:.0f}°</div>
            <div><span style="color:#94a3b8;">Side</span> {side_full}</div>
            <div><span style="color:#94a3b8;">Type</span> {ac_type}</div>
            <div><span style="color:#94a3b8;">Safety</span> +10%</div>
        </div>
        """
        m.get_root().html.add_child(Element(bottom))
        m.get_root().header.add_child(Element("<style>.leaflet-bottom{margin-bottom:48px!important}</style>"))

        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        outfile = f"flare_trace_{ts}.html"
        m.save(outfile)

        print(f"\nMap saved → {outfile}")
        print("• Live slider now runs from 5 kt to 40 kt in 1 kt steps")
        print("• This completely avoids the previous 2 kt / 4 kt artefacts")

        print("\n" + "="*50)
        while True:
            choice = input("Create another Safety plot (Y/N)? ").strip().upper()
            if choice in ["Y", "N"]:
                break
        if choice == "N":
            print("Exiting.")
            break
        print("\nStarting new plot...\n")

if __name__ == "__main__":
    main()