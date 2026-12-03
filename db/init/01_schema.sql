-- Contrato 1: tablas de precios de PrecioAlerta GT.
-- Cualquier cambio a este archivo se hace por pull request aprobado por el equipo.
-- Se ejecuta solo la primera vez que arranca Postgres (con el volumen vacío).

-- Catálogo de series. Una serie es la combinación mercado + producto + medida,
-- porque el MAGA publica el mismo producto en varias unidades y mercados.
CREATE TABLE IF NOT EXISTS productos (
    id          TEXT PRIMARY KEY,            -- nombre corto que usa la API: 'frijol-negro'
    mercado     TEXT NOT NULL,               -- 'La Terminal'
    producto    TEXT NOT NULL,               -- 'Frijol negro, de primera' (tal como lo escribe el MAGA)
    medida      TEXT NOT NULL,               -- 'Quintal'
    grupo       TEXT,                        -- 'Granos básicos', 'Vegetales', ...
    activo      BOOLEAN NOT NULL DEFAULT FALSE,  -- TRUE = lo pronostica el producto
    creado_en   TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (mercado, producto, medida)
);

-- Registro de cada ingesta: de qué archivo salió cada precio y si la carga terminó bien.
CREATE TABLE IF NOT EXISTS cargas (
    id                 SERIAL PRIMARY KEY,
    fuente             TEXT NOT NULL,        -- 'MAGA datos abiertos mensual'
    archivo            TEXT NOT NULL,        -- nombre del ZIP o CSV descargado
    sha256             TEXT NOT NULL,        -- huella del archivo, para no cargar dos veces el mismo
    filas_leidas       INTEGER,
    filas_cargadas     INTEGER,
    filas_descartadas  INTEGER,
    ultimo_dato        DATE,                 -- mes más reciente con precio en el archivo
    estado             TEXT NOT NULL DEFAULT 'en_curso'
                       CHECK (estado IN ('en_curso', 'ok', 'error')),
    iniciada_en        TIMESTAMPTZ NOT NULL DEFAULT now(),
    terminada_en       TIMESTAMPTZ
);

-- Precios mensuales limpios. Reglas del contrato:
--   * una fila por serie y mes (llave primaria);
--   * fecha siempre es el día 1 del mes;
--   * nunca hay precios vacíos: un mes sin oferta simplemente no tiene fila.
CREATE TABLE IF NOT EXISTS precios (
    -- ON UPDATE CASCADE: si una serie cambia de id (por ejemplo, al activarla
    -- con un nombre corto), sus precios la siguen sin volver a cargarlos.
    producto_id  TEXT NOT NULL REFERENCES productos(id) ON UPDATE CASCADE,
    fecha        DATE NOT NULL CHECK (EXTRACT(DAY FROM fecha) = 1),
    precio       NUMERIC(12, 2) NOT NULL CHECK (precio > 0),
    carga_id     INTEGER REFERENCES cargas(id),
    PRIMARY KEY (producto_id, fecha)
);

CREATE INDEX IF NOT EXISTS idx_precios_fecha ON precios (fecha);

-- Último mes con dato real por serie. La API lo usa para el campo ultimo_dato_real.
CREATE OR REPLACE VIEW v_ultimo_dato AS
SELECT p.id AS producto_id,
       p.mercado,
       p.producto,
       p.medida,
       p.activo,
       MAX(pr.fecha) AS ultimo_dato,
       COUNT(pr.*)   AS meses_con_dato
FROM productos p
LEFT JOIN precios pr ON pr.producto_id = p.id
GROUP BY p.id, p.mercado, p.producto, p.medida, p.activo;
