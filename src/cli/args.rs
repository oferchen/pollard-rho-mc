use std::thread;

/// Execution strategy for Pollard's rho cycle walks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StrategyKind {
    Auto,
    Scalar,
    Simd,
}

impl StrategyKind {
    pub fn parse(raw: &str) -> Result<Self, String> {
        match raw.to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "scalar" => Ok(Self::Scalar),
            "simd" => Ok(Self::Simd),
            other => Err(format!(
                "invalid --strategy '{other}' (expected: auto, scalar, simd)"
            )),
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Scalar => "scalar",
            Self::Simd => "simd",
        }
    }
}

/// Output format for search results and benchmarks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OutputFormat {
    Text,
    Csv,
}

impl OutputFormat {
    pub fn parse(raw: &str) -> Result<Self, String> {
        match raw.to_ascii_lowercase().as_str() {
            "text" => Ok(Self::Text),
            "csv" => Ok(Self::Csv),
            other => Err(format!(
                "invalid --format '{other}' (expected: text, csv)"
            )),
        }
    }
}

/// Validated runtime configuration parsed from CLI arguments.
#[derive(Debug, Clone)]
pub struct SearchParams {
    pub bits: Option<usize>,
    pub challenge: String,
    pub workers: usize,
    pub batch_size: u64,
    pub max_batches_per_worker: u64,
    pub strategy: StrategyKind,
    pub seed: u64,
    pub format: OutputFormat,
}

impl SearchParams {
    pub fn parse<I: IntoIterator<Item = String>>(args: I) -> Result<Self, String> {
        let mut iter = args.into_iter().skip(1);
        let mut bits: Option<usize> = None;
        let mut challenge: Option<String> = None;
        let mut workers = thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1);
        let mut batch_size: u64 = 128;
        let mut max_batches_per_worker: u64 = 250_000;
        let mut strategy = StrategyKind::Auto;
        let mut seed: u64 = 0x517c_c1b7_2722_0a95;
        let mut format = OutputFormat::Text;

        while let Some(arg) = iter.next() {
            match arg.as_str() {
                "--bits" => {
                    let v = iter.next().ok_or("--bits requires an integer")?;
                    let parsed = v
                        .parse::<usize>()
                        .map_err(|_| format!("invalid --bits: '{v}'"))?;
                    if parsed == 0 {
                        return Err("--bits must be >= 1".to_string());
                    }
                    bits = Some(parsed);
                }
                "--challenge" => {
                    let v = iter.next().ok_or("--challenge requires a non-empty value")?;
                    if v.is_empty() {
                        return Err("--challenge cannot be empty".to_string());
                    }
                    challenge = Some(v);
                }
                "--workers" => {
                    let v = iter.next().ok_or("--workers requires an integer")?;
                    let parsed = v
                        .parse::<usize>()
                        .map_err(|_| format!("invalid --workers: '{v}'"))?;
                    if parsed == 0 {
                        return Err("--workers must be >= 1".to_string());
                    }
                    workers = parsed;
                }
                "--batch-size" => {
                    let v = iter.next().ok_or("--batch-size requires an integer")?;
                    let parsed = v
                        .parse::<u64>()
                        .map_err(|_| format!("invalid --batch-size: '{v}'"))?;
                    if parsed == 0 {
                        return Err("--batch-size must be >= 1".to_string());
                    }
                    batch_size = parsed;
                }
                "--max-batches" => {
                    let v = iter.next().ok_or("--max-batches requires an integer")?;
                    max_batches_per_worker = v
                        .parse::<u64>()
                        .map_err(|_| format!("invalid --max-batches: '{v}'"))?;
                }
                "--strategy" => {
                    let v = iter.next().ok_or("--strategy requires a value")?;
                    strategy = StrategyKind::parse(&v)?;
                }
                "--seed" => {
                    let v = iter.next().ok_or("--seed requires a u64 value")?;
                    seed = if let Some(hex) = v.strip_prefix("0x").or_else(|| v.strip_prefix("0X")) {
                        u64::from_str_radix(hex, 16)
                            .map_err(|_| format!("invalid hex --seed: '{v}'"))?
                    } else {
                        v.parse::<u64>()
                            .map_err(|_| format!("invalid --seed: '{v}'"))?
                    };
                }
                "--format" => {
                    let v = iter.next().ok_or("--format requires a value")?;
                    format = OutputFormat::parse(&v)?;
                }
                "--help" | "-h" => return Err(Self::usage()),
                other => return Err(format!("unknown flag '{other}'\n\n{}", Self::usage())),
            }
        }

        let challenge =
            challenge.ok_or_else(|| format!("missing required --challenge\n\n{}", Self::usage()))?;

        Ok(Self {
            bits,
            challenge,
            workers,
            batch_size,
            max_batches_per_worker,
            strategy,
            seed,
            format,
        })
    }

    pub fn usage() -> String {
        "\
Usage:
  pollard-rho-mc --challenge <INPUT> [--bits <N>] [--workers <N>] [--batch-size <N>] [--max-batches <N>] [--strategy <auto|scalar|simd>] [--seed <U64>] [--format <text|csv>]

Flags:
  --challenge <INPUT>   Decimal integer, 0x-hex string, or variable-length UTF-8 challenge string
  --bits <N>            Target bit width; masks input to lowest N bits if wider than N
  --workers <N>         Worker threads (default: available CPU cores)
  --batch-size <N>      Polynomial steps per batched GCD check (default: 128)
  --max-batches <N>     Per-worker batch cap (default: 250000)
  --strategy <MODE>     Walk execution strategy: auto, scalar, or simd (default: auto)
  --seed <U64>          Base PRNG seed (decimal or 0x-hex, default: 0x517cc1b727220a95)
  --format <text|csv>   Output format (default: text)"
            .to_string()
    }
}
