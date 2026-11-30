CARGO ?= rustup run stable cargo
# 64-bit composite: 4294967291 (32-bit prime) * 4294967279 (32-bit prime)
CHALLENGE ?= 18446744026572825289
BITS ?= 64
WORKERS ?= $(shell nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 4)
BATCH_SIZE ?= 128
MAX_BATCHES ?= 500000
STRATEGY ?= auto

.PHONY: all build release run test bench clean

all: release

build:
	$(CARGO) build

release:
	$(CARGO) build --release

run: release
	./target/release/pollard-rho-mc \
		--challenge "$(CHALLENGE)" \
		--bits $(BITS) \
		--workers $(WORKERS) \
		--batch-size $(BATCH_SIZE) \
		--max-batches $(MAX_BATCHES) \
		--strategy $(STRATEGY)

test:
	$(CARGO) test --release

bench: release
	@for strat in scalar simd; do \
		for b in 64 128 256 512 1024 2048; do \
			echo "=== Benchmarking strategy=$$strat batch-size=$$b ==="; \
			./target/release/pollard-rho-mc \
				--challenge "18446744026572825289" \
				--bits 64 \
				--workers $(WORKERS) \
				--batch-size $$b \
				--max-batches 500000 \
				--strategy $$strat; \
		done; \
	done

clean:
	$(CARGO) clean
