[English](README-en.md) | [Suomi](README-fi.md)

# neural-api-demo — Itseoppiva rajapintaintegraatio

Erillinen testidemo [`neural-invoke`](../README.md)-projektin alihakemistossa (`neural-api-demo/`). Projekti demonstroi **itseoppivaa rajapintaintegraatiota** (*Self-Learning / Self-Healing API Integration*) eli **"1 Intent → monta muuttuvaa backend-APIa"** -arkkitehtuuria ilman, että demokoodia tai testidataa sotketaan `neural-invoke`:n oman `src/`-hakemiston sekaan.

---

## Miksi tämä demo on olemassa?

Perinteisessä integraatiokoodissa yksikin yllättävä muutos ulkoisen rajapinnan vastausformaatissa (esim. numeron muuttuminen muotoon `"19.95 EUR"`, kentän uudelleennimeäminen, puuttuva kenttä tai muuttunut erotinmerkki) kaataa sovelluksen tai vaatii manuaalisen koodikorjauksen ja uudelleenjulkaisun.

Tämä demo havainnollistaa käytännössä, miten `neural-invoke`-välikerros ratkaisee ongelman **yhdellä jaetulla Intentillä** (`product_quote_normalizer`):

1. **Hot Path (mikrosekunteja):** Kun rajapinnat palauttavat odotettua dataa, esikäännetty natiivi `.so`-solu suorittaa normalisoinnin suoraan muistista ilman LLM-kutsuja.
2. **Hallittu paniikin sieppaus (`-99`):** Kun jokin backend muuttaa formaattiaan ja naiivi `v1`-solu panikoi, C-ABI-välikerros (`neural_exec`) nappaa paniikin hiljaisesti (`-99`) kaatamatta isäntäprosessia ja kirjaa episodisen jäljen (`traces.jsonl`).
3. **Taustalla tapahtuva itseparannus (Meta-Cell):** Välikerros käynnistää Cold Path -korjausketjun (`local_llm` → valinnainen `secondary_llm` → deterministinen `template_fallback`), validoi generoidun Rust-koodin staattisesti, kääntää uuden `.so`-version, ajaa `shadow_test`- ja semanttisen tarkistuksen ja vaihtaa solun livenä (`hot_swap v1 → v2`).
4. **Saumaton jatkuminen:** Epäonnistunut kutsu ajetaan automaattisesti uudelleen korjatulla solulla, ja loput kierrokset kulkevat taas nopealla Hot Pathilla samalla alkuperäisellä Intentillä.

---

## Skenaario: 3 backendia × 6 kierrosta (18 tiedostoa)

Paikalliset JSON-tiedostot hakemistossa `backends/` (`api_{a,b,c}_round_{1..6}.json`) simuloivat kolmea eri tuote-/hintarajapintaa, joiden vastausformaatti muuttuu kierrosten edetessä:

| Kierros | `api_a` | `api_b` | `api_c` | Mitä tapahtuu |
| :---: | :--- | :--- | :--- | :--- |
| **1** | Siisti v1-JSON | Siisti v1-JSON | Siisti v1-JSON | Kaikki 3 ajetaan `HOT v1` -polulla (~10–30 µs) |
| **2** | Siisti v1-JSON | Siisti v1-JSON | Siisti v1-JSON | Kaikki 3 ajetaan `HOT v1` -polulla |
| **3** | `"price": "19.95 EUR"` *(yksikkö)* | Siisti v1-JSON | `product_id`, `unit_price`, `available` *(uudelleennimetyt kentät)* | **`api_a` aiheuttaa `-99`-paniikin → Meta-Cell korjaa `v1 → v2` → uusintayritys + B & C onnistuvat** |
| **4** | `"price": "24,50 EUR"`, ei `currency`-kenttää | `cost`, ei `in_stock`-kenttää | `{"raw": "sku=...;price=...;..."}` *(`;`-erotin)* | Kaikki 3 ajetaan `HOT v2` -polulla |
| **5** | `item_code`, `"14,90€"` | `amount`: `"9.80 EUR"`, puuttuvia kenttiä | `{"raw": "product_id=...|stock=yes"}` *(`\|`-erotin)* | Kaikki 3 ajetaan `HOT v2` -polulla |
| **6** | Siisti v1-JSON *(taaksepäin yhteensopivuus)* | `product_code`, `price_eur`: `"15.60 EUR"` | `{"raw": "sku=...|price=88,40 EUR|in_stock=false"}` | Kaikki 3 ajetaan `HOT v2` -polulla |

Kaikki 18 syötettä normalisoidaan saman Intentin läpi yhtenäiseen muotoon:
```json
{
  "sku": "WIDGET-103",
  "price_eur": 19.95,
  "currency": "EUR",
  "in_stock": true
}
```

---

## Käyttö

Kaikki komennot ajetaan `neural-api-demo`-hakemistossa:

```bash
cd neural-api-demo
```

### 1. Live GUI -dashboard (suositeltu esityksiin)

```bash
cargo run --release -- --gui
```

Avaa selaimessa osoite **`http://127.0.0.1:8090`** (portin voi vaihtaa parametrilla `--port 8095`).

Näkymässä on livenä:
- **Ohjaus:** `▶ Aja kaikki`, `⏭ Seuraava kierros`, `↺ Resetoi`, kierrosmittari (`0 / 6`), aktiivisen solun versio (`v1` / `v1 → v2`) ja `MetaGuard`-tila.
- **Itseparannuksen putki (`Self-Heal Pipeline`):** näyttää vaiheittain etenemisen paniikin osuessa: `PANIC (-99)` → `traces.jsonl` → `local_llm / fallback` → `validate` → `shadow_test` → `hot_swap (v1 → v2)`.
- **3 rinnakkaista API-korttia (`api_a`, `api_b`, `api_c`):** raaka tiedostosyöte, normalisoitu JSON-tulos, C-ABI-suoritusaika (`µs`) sekä värikoodattu tila (**🟢 Hot Path**, **🔴 Paniikki -99**, **🟡 Korjataan / Healed**).
- **Tiivis tapahtumaloki:** kaikki tapahtumat aikajärjestyksessä ja käytetty generaattorilähde (`local_llm`, `secondary_llm` tai `template_fallback`).

> **Suoritusjärjestys live-näkymässä:** Kun kierroksella 3 `api_a` tuo uuden muuttuneen syötteen (`"19.95 EUR"`), raakasyöte näkyy kortilla heti **ennen korjausta** punaisen **🔴 Paniikki -99** -tilan kanssa. Kun itseparannusputki on suorittanut `hot_swap (v1 → v2)` -vaihdon, sama syöte ajetaan automaattisesti uudelleen (**🟡 Healed → v2**) ja loput kierroksen rajapinnat (`api_b`, `api_c`) ajetaan suoraan korjatulla `v2`-solulla.

### 2. Komentoriviajo (CLI)

```bash
# Aja koko 6 kierroksen demo puhtaalta pöydältä
cargo run --release -- --reset

# Tarkastele tallennettuja soluja, jälkiä ja MetaGuard-tilaa terminaalissa
cargo run --release -- --inspect

# Vie itsenäinen offline-HTML-raportti (.neural_api_demo/report.html)
cargo run --release -- --export-html
```

### 3. Paikallinen LLM vs. offline-fallback

- Jos paikallinen OpenAI-yhteensopiva LLM-palvelin (esim. `llama-server`) on käynnissä osoitteessa `http://127.0.0.1:8080/v1/chat/completions`, Meta-Cell yrittää ensin syntetisoida korjatun Rust-solun sillä (`local_llm`).
- Valinnaisen varamallin voi määrittää ympäristömuuttujilla `NEURAL_SECONDARY_LLM_ENDPOINT` ja `NEURAL_SECONDARY_LLM_MODEL`.
- Jos LLM-palvelinta ei ole käynnissä, demo toimii täysin offline-tilassa `template_fallback`-kandidaatilla.

### 4. Automaattinen integraatiotesti

```bash
cargo test
```

Testi ajaa kaikki 18 tiedostoa läpi, varmistaa että kierrokset 1–2 onnistuvat `v1`-solulla, kierroksen 3 `api_a` laukaisee `-99`-paniikin ja hot-swapin, ja loput kierrokset normalisoituvat oikein.

---

> **Ydinajatus pähkinänkuoressa:**
> - **Hot Path** pyörii natiivina Rust-koodina (`.so`) mikrosekunneissa ilman LLM-kutsuja.
> - **Cold Path** (paikallinen LLM) herää vasta skeemamuutoksen (`PANIC (-99)`) osuessa kohdalle, validoi uuden solun `shadow_test`:illä ja vaihtaa sen lennosta (`v1 → v2 → v3`).
