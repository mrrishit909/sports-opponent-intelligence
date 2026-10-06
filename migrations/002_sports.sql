-- Domain model. Names follow the blueprint's schema; additions are marked (+).

CREATE TABLE leagues (id uuid PRIMARY KEY, tenant_id uuid NOT NULL REFERENCES tenants UNIQUE, name text NOT NULL, season text NOT NULL, model_seed int NOT NULL, our_team int NOT NULL, next_opponent int NOT NULL);   -- (+)
SELECT enable_tenant_rls('leagues');

CREATE TABLE teams (id uuid PRIMARY KEY, tenant_id uuid NOT NULL REFERENCES tenants, league_id uuid NOT NULL REFERENCES leagues ON DELETE CASCADE, ordinal int NOT NULL, name text NOT NULL, league text NOT NULL, season text NOT NULL, UNIQUE (league_id, ordinal));
SELECT enable_tenant_rls('teams');

CREATE TABLE players (id uuid PRIMARY KEY, tenant_id uuid NOT NULL REFERENCES tenants, team_id uuid NOT NULL REFERENCES teams ON DELETE CASCADE, ordinal int NOT NULL, external_id text NOT NULL, name text NOT NULL, position text NOT NULL);
SELECT enable_tenant_rls('players');

CREATE TABLE lineups (id uuid PRIMARY KEY, tenant_id uuid NOT NULL REFERENCES tenants, team_id uuid NOT NULL REFERENCES teams ON DELETE CASCADE, ordinal int NOT NULL, player_ordinals int[] NOT NULL, label text NOT NULL, UNIQUE (team_id, ordinal));   -- (+) five-man defensive units
SELECT enable_tenant_rls('lineups');

CREATE TABLE games (id uuid PRIMARY KEY, tenant_id uuid NOT NULL REFERENCES tenants, league_id uuid NOT NULL REFERENCES leagues ON DELETE CASCADE, ordinal int NOT NULL, home_team uuid NOT NULL REFERENCES teams, away_team uuid NOT NULL REFERENCES teams, played_at timestamptz NOT NULL, venue text NOT NULL,
  analyzed boolean NOT NULL DEFAULT false);   -- (+)
SELECT enable_tenant_rls('games');

CREATE TABLE video_assets (id uuid PRIMARY KEY, tenant_id uuid NOT NULL REFERENCES tenants, game_id uuid NOT NULL REFERENCES games ON DELETE CASCADE, uri text NOT NULL, fps numeric NOT NULL, duration_s numeric NOT NULL, checksum text NOT NULL, registered_at timestamptz NOT NULL DEFAULT now());
SELECT enable_tenant_rls('video_assets');

CREATE TABLE tracks (game_id uuid NOT NULL REFERENCES games ON DELETE CASCADE, frame_no bigint NOT NULL, track_id bigint NOT NULL, player_id uuid, x numeric NOT NULL, y numeric NOT NULL, confidence numeric NOT NULL DEFAULT 1, tenant_id uuid NOT NULL REFERENCES tenants,
  PRIMARY KEY (game_id, frame_no, track_id));
SELECT enable_tenant_rls('tracks');

CREATE TABLE events (id uuid PRIMARY KEY, tenant_id uuid NOT NULL REFERENCES tenants, game_id uuid NOT NULL REFERENCES games ON DELETE CASCADE, period int NOT NULL, clock_ms bigint NOT NULL, event_type text NOT NULL, team_id uuid NOT NULL REFERENCES teams, player_id uuid, payload jsonb NOT NULL,
  ordinal int NOT NULL, source text NOT NULL, corrected boolean NOT NULL DEFAULT false);   -- (+) possession number, where the label came from (log, tracking, analyst)
CREATE INDEX events_team ON events (team_id, event_type);
SELECT enable_tenant_rls('events');

CREATE TABLE annotations (id uuid PRIMARY KEY, tenant_id uuid NOT NULL REFERENCES tenants, event_id uuid NOT NULL REFERENCES events ON DELETE CASCADE, was text NOT NULL, now text NOT NULL, note text NOT NULL, by_actor uuid NOT NULL, at timestamptz NOT NULL DEFAULT now(),
  for_retraining boolean NOT NULL DEFAULT true);   -- (+) the human correction loop
SELECT enable_tenant_rls('annotations');

CREATE TABLE tactical_patterns (id uuid PRIMARY KEY, tenant_id uuid NOT NULL REFERENCES tenants, team_id uuid NOT NULL REFERENCES teams ON DELETE CASCADE, label text NOT NULL, context jsonb NOT NULL, support numeric NOT NULL, outcome_stats jsonb NOT NULL, model_version text NOT NULL,
  computed_at timestamptz NOT NULL DEFAULT now(), UNIQUE (team_id, label));
SELECT enable_tenant_rls('tactical_patterns');

CREATE TABLE simulations (id uuid PRIMARY KEY, tenant_id uuid NOT NULL REFERENCES tenants, opponent_id uuid NOT NULL REFERENCES teams, request jsonb NOT NULL, result jsonb NOT NULL, created_by uuid NOT NULL, created_at timestamptz NOT NULL DEFAULT now());   -- (+)
SELECT enable_tenant_rls('simulations');
