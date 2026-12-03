-- Variables externas: clima en zonas productoras y calendario de eventos.
-- Idempotente: los scripts de ingesta lo vuelven a aplicar en cada carga, así
-- las tablas nuevas aparecen sin tener que borrar el volumen de Postgres.

-- Zonas productoras donde se mide el clima (definidas en ingest/zonas.yml).
CREATE TABLE IF NOT EXISTS zonas (
    id            TEXT PRIMARY KEY,          -- 'chimaltenango'
    nombre        TEXT NOT NULL,             -- 'Chimaltenango'
    region        TEXT NOT NULL,             -- 'altiplano', 'granos', ...
    lat           NUMERIC(7, 4) NOT NULL,
    lon           NUMERIC(7, 4) NOT NULL
);

-- Clima mensual por zona. Solo se guardan meses completos.
CREATE TABLE IF NOT EXISTS clima_mensual (
    zona_id         TEXT NOT NULL REFERENCES zonas(id) ON UPDATE CASCADE ON DELETE CASCADE,
    fecha           DATE NOT NULL CHECK (EXTRACT(DAY FROM fecha) = 1),
    lluvia_mm       NUMERIC(8, 1) NOT NULL CHECK (lluvia_mm >= 0),   -- lluvia total del mes
    dias_lluvia     SMALLINT NOT NULL,                               -- días con 1 mm o más
    temp_media_c    NUMERIC(5, 2),                                   -- promedio de la temperatura diaria
    fuente          TEXT NOT NULL,                                   -- 'open-meteo era5_land'
    actualizado_en  TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (zona_id, fecha)
);

-- Promedio por región: es lo que normalmente usará el modelo.
CREATE OR REPLACE VIEW v_clima_region AS
SELECT z.region,
       c.fecha,
       ROUND(AVG(c.lluvia_mm), 1)    AS lluvia_mm,
       ROUND(AVG(c.dias_lluvia), 1)  AS dias_lluvia,
       ROUND(AVG(c.temp_media_c), 2) AS temp_media_c,
       COUNT(*)                      AS zonas
FROM clima_mensual c
JOIN zonas z ON z.id = c.zona_id
GROUP BY z.region, c.fecha;

-- Eventos que alteran los precios (definidos en ingest/eventos.yml).
CREATE TABLE IF NOT EXISTS eventos (
    id           TEXT PRIMARY KEY,           -- 'bloqueos-2023'
    nombre       TEXT NOT NULL,
    tipo         TEXT NOT NULL CHECK (tipo IN ('clima', 'social', 'sanitario', 'economico')),
    inicio       DATE NOT NULL,
    fin          DATE NOT NULL,
    descripcion  TEXT,
    fuente       TEXT,
    CHECK (fin >= inicio)
);

-- Una fila por evento y mes afectado: se usa como variable 0/1 en el modelo.
CREATE OR REPLACE VIEW v_eventos_mes AS
SELECT e.id AS evento_id,
       e.tipo,
       m::date AS fecha
FROM eventos e
CROSS JOIN LATERAL generate_series(
    date_trunc('month', e.inicio), date_trunc('month', e.fin), interval '1 month'
) AS m;
