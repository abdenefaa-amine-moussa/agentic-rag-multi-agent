-- =============================================================================
-- Base de données relationnelle : Suivi DevOps & Ingénierie Logicielle
-- Cohérente avec le corpus documentaire (Git, Python, Kubernetes)
-- 3 tables liées par clés étrangères : teams -> services -> incidents
-- =============================================================================

PRAGMA foreign_keys = ON;

DROP TABLE IF EXISTS incidents;
DROP TABLE IF EXISTS services;
DROP TABLE IF EXISTS teams;

-- 1. Équipes d'ingénierie
CREATE TABLE teams (
    team_id     INTEGER PRIMARY KEY AUTOINCREMENT,
    name        TEXT NOT NULL UNIQUE,
    lead        TEXT NOT NULL,
    location    TEXT NOT NULL,
    budget_eur  INTEGER NOT NULL CHECK (budget_eur >= 0)
);

-- 2. Microservices déployés (liés aux équipes)
CREATE TABLE services (
    service_id       INTEGER PRIMARY KEY AUTOINCREMENT,
    name             TEXT NOT NULL UNIQUE,
    team_id          INTEGER NOT NULL,
    language         TEXT NOT NULL,
    python_version   TEXT,
    k8s_namespace    TEXT NOT NULL,
    replicas         INTEGER NOT NULL CHECK (replicas >= 0),
    git_repo         TEXT NOT NULL,
    status           TEXT NOT NULL CHECK (status IN ('Healthy', 'Degraded', 'Maintenance')),
    last_deploy_date TEXT NOT NULL,
    FOREIGN KEY (team_id) REFERENCES teams(team_id) ON DELETE CASCADE
);

-- 3. Incidents techniques en production (liés aux services)
CREATE TABLE incidents (
    incident_id      INTEGER PRIMARY KEY AUTOINCREMENT,
    service_id       INTEGER NOT NULL,
    title            TEXT NOT NULL,
    category         TEXT NOT NULL CHECK (category IN ('Kubernetes', 'Python', 'Git', 'Network')),
    severity         TEXT NOT NULL CHECK (severity IN ('P1', 'P2', 'P3')),
    status           TEXT NOT NULL CHECK (status IN ('Open', 'Investigating', 'Resolved')),
    duration_minutes INTEGER NOT NULL CHECK (duration_minutes >= 0),
    reported_at      TEXT NOT NULL,
    root_cause       TEXT NOT NULL,
    FOREIGN KEY (service_id) REFERENCES services(service_id) ON DELETE CASCADE
);

-- =============================================================================
-- Données d'alimentation (Seed)
-- =============================================================================

INSERT INTO teams (team_id, name, lead, location, budget_eur) VALUES
(1, 'Platform K8s',     'Sami Ben Ali',     'Tunis',    180000),
(2, 'Backend Python',   'Ines Trabelsi',    'Sousse',   150000),
(3, 'DevTools & Git',   'Youssef Mansour',  'Sfax',     110000),
(4, 'Data Engineering', 'Meriem Gharbi',    'Tunis',    165000);

INSERT INTO services (service_id, name, team_id, language, python_version, k8s_namespace, replicas, git_repo, status, last_deploy_date) VALUES
(1, 'api-gateway',        1, 'Go',     NULL,    'prod-ingress',   4, 'git@corp:platform/api-gateway.git',      'Healthy',     '2026-10-12'),
(2, 'pod-autoscaler',     1, 'Go',     NULL,    'kube-system',    2, 'git@corp:platform/pod-autoscaler.git',   'Degraded',    '2026-10-18'),
(3, 'auth-service',       2, 'Python', '3.12',  'prod-backend',   3, 'git@corp:backend/auth-service.git',      'Healthy',     '2026-10-15'),
(4, 'billing-worker',     2, 'Python', '3.11',  'prod-backend',   2, 'git@corp:backend/billing-worker.git',    'Degraded',    '2026-10-19'),
(5, 'notification-api',   2, 'Python', '3.12',  'prod-backend',   3, 'git@corp:backend/notification-api.git',  'Healthy',     '2026-10-08'),
(6, 'git-mirror-sync',    3, 'Python', '3.11',  'prod-devtools',  2, 'git@corp:devtools/git-mirror-sync.git',  'Healthy',     '2026-10-10'),
(7, 'ci-runner-manager',  3, 'Go',     NULL,    'prod-devtools',  5, 'git@corp:devtools/ci-runner-manager.git','Maintenance', '2026-10-20'),
(8, 'etl-pipeline',       4, 'Python', '3.10',  'prod-data',      4, 'git@corp:data/etl-pipeline.git',         'Degraded',    '2026-10-17');

INSERT INTO incidents (incident_id, service_id, title, category, severity, status, duration_minutes, reported_at, root_cause) VALUES
(1, 2, 'CrashLoopBackOff sur les Pods sidecar',            'Kubernetes', 'P1', 'Investigating', 145, '2026-10-19 08:30', 'Conteneur sidecar de logs bloqué faute de volume partagé monté correctement'),
(2, 1, 'Échec de liveness probe sur ingress Pod',          'Kubernetes', 'P2', 'Resolved',       40, '2026-10-14 14:15', 'Timeout trop court sur la sonde HTTP lors d un pic de trafic'),
(3, 4, 'ModuleNotFoundError au démarrage du worker',       'Python',     'P1', 'Open',          180, '2026-10-19 10:00', 'Variable PYTHONPATH absente dans le conteneur empêchant la résolution dans sys.path'),
(4, 3, 'Exception ZeroDivisionError non capturée',         'Python',     'P2', 'Resolved',       55, '2026-10-16 11:20', 'Absence de bloc try/except sur le calcul du taux de rafraîchissement de token'),
(5, 8, 'OOMKilled sur Pod ETL nocturne',                   'Kubernetes', 'P1', 'Resolved',      110, '2026-10-17 03:45', 'Limite mémoire du Pod dépassée lors du chargement de fichiers Parquet'),
(6, 8, 'ImportError circulaire entre sous-modules',        'Python',     'P2', 'Investigating',  75, '2026-10-18 16:00', 'Dépendance croisée dans __init__.py après refactoring du package'),
(7, 6, 'Fichiers temporaires commités par erreur',         'Git',        'P3', 'Resolved',       25, '2026-10-11 09:10', 'Motif *~ et *.log manquant dans le fichier .gitignore du dépôt'),
(8, 7, 'Conflit lors d un git commit -a automatisé',       'Git',        'P2', 'Resolved',       60, '2026-10-15 17:40', 'Fichiers suivis modifiés simultanément sans passage par la zone de staging'),
(9, 5, 'Latence élevée vers le broker SMTP',               'Network',    'P3', 'Resolved',       30, '2026-10-09 13:05', 'Saturation temporaire de la bande passante sortante du cluster'),
(10, 4, 'Pod bloqué en état Pending',                      'Kubernetes', 'P1', 'Resolved',       95, '2026-10-12 07:50', 'Ressources CPU insuffisantes sur les nœuds disponibles du namespace prod-backend');
