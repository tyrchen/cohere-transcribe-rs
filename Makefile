build:
	@cargo build --workspace

web-build:
	@cd apps/web && bun install --frozen-lockfile && bun run build

release-build: web-build
	@cargo build --release -p cohere-transcribe-cli

release-archive: release-build
	@ver=$$(sed -n 's/^version = "\([^"]*\)"/\1/p' Cargo.toml | head -n 1); \
	tdir=$$(cargo metadata --no-deps --format-version 1 | python3 -c "import sys,json; print(json.load(sys.stdin)['target_directory'])"); \
	archive="$${tdir}/release/cohere-transcribe-v$${ver}-aarch64-apple-darwin.tar.gz"; \
	tar -czf "$$archive" -C "$${tdir}/release" cohere-transcribe; \
	(cd "$${tdir}/release" && shasum -a 256 "cohere-transcribe-v$${ver}-aarch64-apple-darwin.tar.gz" > "cohere-transcribe-v$${ver}-aarch64-apple-darwin.tar.gz.sha256"); \
	ls -lh "$$archive" "$${archive}.sha256" && cat "$${archive}.sha256"

install: web-build
	@cargo install --path apps/cli --locked --force

golden-parity:
	@cargo run --release -p cohere-transcribe --example golden_parity

package-check: web-build
	@cargo publish --dry-run --allow-dirty -p cohere-transcribe-core
	@cargo package --no-verify --allow-dirty -p cohere-transcribe-metal-runtime
	@cargo package --no-verify --allow-dirty -p cohere-transcribe
	@cargo package --no-verify --allow-dirty -p cohere-transcribe-server
	@cargo package --no-verify --allow-dirty -p cohere-transcribe-cli

check:
	@cargo check --workspace --all-targets --all-features

fmt:
	@cargo +nightly fmt --all

lint:
	@cargo +nightly fmt --all -- --check
	@cargo clippy --workspace --all-targets --all-features -- -D warnings

test:
	@cargo nextest run --workspace --all-features
	@cargo test --workspace --all-features --doc

audit:
	@cargo audit
	@cargo deny check

ci: lint test audit

doc-backend:
	@if command -v clade >/dev/null 2>&1 && clade auth status --json 2>/dev/null | grep -q '"origin"'; then \
		echo clade; \
	elif command -v clade >/dev/null 2>&1; then \
		echo "clade is installed but not logged in: run 'clade login' (or 'clade doctor')" >&2; \
		exit 1; \
	else \
		echo local; \
	fi

check-agent-sync:
	@test -f AGENTS.md || { echo "Missing AGENTS.md"; exit 1; }

release:
	@cargo release tag --execute
	@git cliff -o CHANGELOG.md
	@git commit -a -n -m "Update CHANGELOG.md" || true
	@git push origin master
	@cargo release push --execute

update-submodule:
	@git submodule update --init --recursive --remote

.PHONY: build web-build release-build release-archive install golden-parity package-check check fmt lint test audit ci doc-backend check-agent-sync release update-submodule
