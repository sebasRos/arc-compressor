// ARC Compression CLI
use arc_compression::{compress, decompress, ArcConfig};
use std::{env, fs, time::Instant};

fn print_usage() {
    eprintln!("Usage:");
    eprintln!("  arc compress   <input> <output> [preset: default|text|tensor|fast]");
    eprintln!("  arc decompress <input> <output>");
    eprintln!("  arc bench      <input>");
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        print_usage();
        std::process::exit(1);
    }

    match args[1].as_str() {
        "compress" | "c" => {
            if args.len() < 4 {
                print_usage();
                std::process::exit(1);
            }
            let input = fs::read(&args[2]).expect("Cannot read input");
            let config = match args.get(4).map(|s| s.as_str()) {
                Some("text") => ArcConfig::text_preset(),
                Some("tensor") => ArcConfig::tensor_preset(),
                Some("fast") => ArcConfig::fast_preset(),
                _ => ArcConfig::default(),
            };
            let t = Instant::now();
            let out = compress(&input, &config);
            let elapsed = t.elapsed();
            fs::write(&args[3], &out).expect("Cannot write output");
            let ratio = out.len() as f64 / input.len() as f64;
            println!(
                "ARC Compressed: {} -> {} bytes ({:.2}%)",
                input.len(),
                out.len(),
                ratio * 100.0
            );
            println!(
                "Time: {:.2?}  Throughput: {:.2} MB/s",
                elapsed,
                input.len() as f64 / 1e6 / elapsed.as_secs_f64()
            );
        }
        "decompress" | "d" => {
            if args.len() < 4 {
                print_usage();
                std::process::exit(1);
            }
            let input = fs::read(&args[2]).expect("Cannot read input");
            let t = Instant::now();
            let out = decompress(&input).expect("Decompression failed");
            let elapsed = t.elapsed();
            fs::write(&args[3], &out).expect("Cannot write output");
            println!("ARC Decompressed: {} -> {} bytes", input.len(), out.len());
            println!(
                "Time: {:.2?}  Throughput: {:.2} MB/s",
                elapsed,
                out.len() as f64 / 1e6 / elapsed.as_secs_f64()
            );
        }
        "bench" | "b" => {
            if args.len() < 3 {
                print_usage();
                std::process::exit(1);
            }
            let input = fs::read(&args[2]).expect("Cannot read input");

            let presets = [
                ("default", ArcConfig::default()),
                ("text", ArcConfig::text_preset()),
                ("tensor", ArcConfig::tensor_preset()),
                ("fast", ArcConfig::fast_preset()),
            ];

            println!("=== ARC Benchmark: {} bytes ===", input.len());
            println!(
                "{:<10} {:>10} {:>10} {:>12} {:>12}",
                "Preset", "In", "Out", "Ratio", "Compress MB/s"
            );
            println!("{}", "-".repeat(60));

            for (name, config) in &presets {
                let t = Instant::now();
                let compressed = compress(&input, config);
                let comp_time = t.elapsed();

                let t2 = Instant::now();
                let _dec = decompress(&compressed).expect("decomp failed");
                let _dec_time = t2.elapsed();

                let ratio = compressed.len() as f64 / input.len() as f64;
                let throughput = input.len() as f64 / 1e6 / comp_time.as_secs_f64();

                println!(
                    "{:<10} {:>10} {:>10} {:>11.1}% {:>11.1}",
                    name,
                    input.len(),
                    compressed.len(),
                    ratio * 100.0,
                    throughput
                );
            }
        }
        _ => {
            print_usage();
            std::process::exit(1);
        }
    }
}
