CARGO ?= rustup run stable cargo
# 64-bit composite: 4294967291 (32-bit prime) * 4294967279 (32-bit prime)
CHALLENGE ?= 18446744026572825289
BITS ?= 64
WORKERS ?= $(shell nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 4)
BATCH_SIZE ?= 128
MAX_BATCHES ?= 500000
STRATEGY ?= auto
SEED ?= 0x517cc1b727220a95
REPEATS ?= 5
CSV_OUT ?= bench.csv
SUMMARY_OUT ?= bench_summary.csv

.PHONY: all build release run test bench csv-bench clean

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
		--strategy $(STRATEGY) \
		--seed $(SEED)

test:
	$(CARGO) test --release

bench: release
	@for strat in scalar simd; do \
		for b in 64 128 256 512 1024 2048; do \
			echo "=== Benchmarking strategy=$$strat batch-size=$$b ==="; \
			./target/release/pollard-rho-mc \
				--challenge "$(CHALLENGE)" \
				--bits $(BITS) \
				--workers $(WORKERS) \
				--batch-size $$b \
				--max-batches $(MAX_BATCHES) \
				--strategy $$strat \
				--seed $(SEED); \
		done; \
	done

csv-bench: release
	@header_printed=0; \
	: > "$(CSV_OUT)"; \
	printf 'bits,strategy,workers,batch_size,repeats,avg_batches,avg_approx_steps,avg_steps_per_sec,avg_elapsed_ms,factors\n' > "$(SUMMARY_OUT)"; \
	for strat in scalar simd; do \
		for b in 64 128 256 512 1024 2048; do \
			sum_batches=0; \
			sum_steps=0; \
			sum_tps=0; \
			sum_ms=0; \
			last_factors=""; \
			rep=1; \
			while [ "$$rep" -le "$(REPEATS)" ]; do \
				cur_seed=$$(( $(SEED) + rep - 1 )); \
				out=$$(./target/release/pollard-rho-mc \
					--challenge "$(CHALLENGE)" \
					--bits $(BITS) \
					--workers $(WORKERS) \
					--batch-size $$b \
					--max-batches $(MAX_BATCHES) \
					--strategy $$strat \
					--seed "$$cur_seed" \
					--format csv); \
				if [ "$$header_printed" -eq 0 ]; then \
					printf '%s\n' "$$out" > "$(CSV_OUT)"; \
					header_printed=1; \
				else \
					printf '%s\n' "$$out" | tail -n +2 >> "$(CSV_OUT)"; \
				fi; \
				row=$$(printf '%s\n' "$$out" | tail -n +2); \
				r_batches=$$(printf '%s' "$$row" | awk -F',' '{print $$5}'); \
				r_steps=$$(printf '%s' "$$row" | awk -F',' '{print $$6}'); \
				r_tps=$$(printf '%s' "$$row" | awk -F',' '{print $$7}'); \
				r_ms=$$(printf '%s' "$$row" | awk -F',' '{print $$8}'); \
				last_factors=$$(printf '%s' "$$row" | awk -F',' '{for(i=9;i<=NF;i++) printf "%s%s", $$i, (i<NF?",":"")}'); \
				sum_batches=$$(awk "BEGIN {print $$sum_batches + $$r_batches}"); \
				sum_steps=$$(awk "BEGIN {print $$sum_steps + $$r_steps}"); \
				sum_tps=$$(awk "BEGIN {print $$sum_tps + $$r_tps}"); \
				sum_ms=$$(awk "BEGIN {print $$sum_ms + $$r_ms}"); \
				rep=$$(( rep + 1 )); \
			done; \
			awk -v bits="$(BITS)" -v strat="$$strat" -v w="$(WORKERS)" -v b="$$b" \
				-v reps="$(REPEATS)" -v sb="$$sum_batches" -v ss="$$sum_steps" \
				-v st="$$sum_tps" -v sm="$$sum_ms" -v fac="$$last_factors" 'BEGIN { \
				printf "%s,%s,%s,%s,%s,%.2f,%.2f,%.2f,%.2f,%s\n", \
					bits, strat, w, b, reps, sb/reps, ss/reps, st/reps, sm/reps, fac \
			}' >> "$(SUMMARY_OUT)"; \
		done; \
	done; \
	echo "=== Raw CSV ($(CSV_OUT)) ==="; \
	cat "$(CSV_OUT)"; \
	echo "=== Summary CSV ($(SUMMARY_OUT)) ==="; \
	cat "$(SUMMARY_OUT)"

clean:
	$(CARGO) clean
