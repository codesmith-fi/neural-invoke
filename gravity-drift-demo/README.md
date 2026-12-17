# Unexpected Gravity Drift (`neural-invoke` + `thengine`)

Interaktiivinen, pelimäinen demo `neural-invoke`-projektille, jossa avaruusaluksen `nav_controller`-ohjaussolu korjaa itse itsensä lennossa odottamattoman painovoimakaivon aiheuttaman kurssipoikkeaman (*trajectory drift*) seurauksena.

## Arkkitehtuuri

Simulaation fysiikka ja `neural-invoke`-logiikka (**Model/Controller**) on eriytetty tiukasti renderöintikerroksesta (**View**):

- **`core/` (Rust, 0 UI-riippuvuutta):**
  - 3D-yhteensopiva koordinaatisto (`Vec3`), Newtonin painovoima Plummer-pehmennyksellä, IMU-pohjainen häiriökiihtyvyyden mittaus (`measured_accel`) sekä kurssipoikkeaman (`drift`) laskenta.
  - Oikea `neural-invoke`-solu (`nav_controller` `.so`, C-ABI Hot Path):
    - **v1**: nollapainovoiman olettava yksinkertainen ohjaussolu.
    - **Meta-Cell korjausputki** (taustasäikeessä, ei pysäytä 60+ FPS renderöintiä):
      1. `v1` merkitään karanteeniin (`MetaGuard` + negatiivinen `Trace`).
      2. Meta-Cell syntetisoi `v2`-solun (`PrimaryLlm` → optional `SecondaryLlm` → deterministinen `TemplateFallback`), joka kompensoi `measured_accel`-kiihtyvyyden.
      3. `shadow_test` + 6-skenaarion fysiikkarollout (sis. 3D-skenaario) laskee `shadow pass rate` -arvon ja tuottaa visuaalisen **haamulentoradan**.
      4. `attempt_hot_swap_with_source` vaihtaa aktiivisen `.so`-solun lennossa (`v1 → v2`) ja käynnistää probation-ikkunan.
  - Eksportoi ohuen C-ABI-rajapinnan (`libgravity_drift_core.so`, header `core/include/gravity_drift_ffi.h`).
- **`view-thengine/` (C++20 / SDL3 GPU):**
  - Käyttää [`thengine`](https://github.com/codesmith-fi/thengine)-pelimoottoria (`Game`, `GameStateManager`, `GravityDemoState`, `WarpGrid`, `VectorBatch`, `PostProcessBloom`, `UIVectorFrame`, `SpriteFont`).
  - Lukee `SimSnapshot`-tilan `SimBridge`-luokan kautta, joten samaa ydintä voidaan renderöidä sekä 2D- että 3D-näkymässä.

## Käännös ja käynnistys

### 1. Itsenäinen CMake-build (`FetchContent` hakee `thengine`:n automaattisesti)

Ylätason [CMakeLists.txt](CMakeLists.txt) kääntää automaattisesti ensin Rust-ytimen (`libgravity_drift_core.so`), hakee `thengine`:n `FetchContent`:lla (`https://github.com/codesmith-fi/thengine.git`) ja linkittää natiivin binäärin sekä kopioi `.so`:n ja shaderit/fontin samaan hakemistoon:

```bash
cd gravity-drift-demo
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
cd build/view-thengine && ./gravity-drift-demo
```

Tai koko pääprojektin juuresta (`neural-invoke/`), joka kääntää samalla `neural-invoke`:n, `neural-api-demo`:n ja `gravity-drift-demo`:n:

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
ctest --test-dir build --output-on-failure
```

Jos `thengine` on jo paikallisesti levyllä tai järjestelmässä on valmis SDL3, voit ohittaa haun:

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release -DTHENGINE_DIR=/polku/thengine -DTHENGINE_FETCH_SDL=OFF
cmake --build build --parallel
```

Vaihtoehtoisesti mukana on myös nopea skripti:

```bash
cd gravity-drift-demo
./build_and_run.sh
# tai paikallisella thengine:llä:
THENGINE_DIR=/polku/thengine THENGINE_FETCH_SDL=OFF ./build_and_run.sh
```

### 2. Headless CLI smoke-testi ja Rust-ytimen yksikkötestit

```bash
cd gravity-drift-demo/core
cargo test
cargo run --release --bin gravity-drift-cli
```

## Ohjaimet

| Toiminto | Näppäin / Hiiri |
| :--- | :--- |
| Lisää painovoimakaivo aluksen eteen | `Space` / `G` tai **INJECT GRAVITY WELL** -nappi |
| Sijoita painovoimakaivo vapaaseen paikkaan | **Vasen klikkaus** lentokentälle |
| Attract / Interaktiivinen tila | `A` tai **ATTRACT** -nappi |
| Tauko / Jatka | `P` tai **PAUSE** -nappi |
| Tyhjennä painovoimakaivot | `C` tai **CLEAR** -nappi |
| Aloita alusta (`v1` / alkutilanne) | `F1`, `R` tai **RESET** -nappi |
| Bloom päälle / pois | `B` |
| Lopeta | `Esc` |
