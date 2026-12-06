use kinetic_gguf::GgufFile;

fn main() {
    let path = std::env::args().nth(1).expect("path");
    let f = GgufFile::open(path).expect("open");
    let h = f.header();
    for (k, v) in &h.metadata {
        if k.starts_with("tokenizer") {
            continue;
        }
        let s = format!("{v:?}");
        let s = if s.len() > 220 {
            format!("{}...", &s[..220])
        } else {
            s
        };
        println!("{k} = {s}");
    }
    println!("--- tensors {} ---", h.tensors.len());
    for t in &h.tensors {
        println!("{} {:?} {:?}", t.name, t.dims, t.ty);
    }
}
