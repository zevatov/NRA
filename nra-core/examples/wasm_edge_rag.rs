use nra_core::BetaReader;
use nra_core::vector_index::VectorIndex;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("🌐 [WASI Edge RAG] Initializing WASM Edge RAG pipeline...");

    // Create a mock dataset and index to demonstrate WASM compatibility
    let temp_dir = std::env::temp_dir();
    let archive_path = temp_dir.join("wasi_test.nra");

    println!(
        "📦 Creating a temporary archive for demonstration: {:?}",
        archive_path
    );

    // Create an archive with some text documents
    let mut writer = nra_core::BetaWriter::new();
    writer.set_name("WASM RAG Dataset");
    writer.add_file("doc_1", b"WASM Edge is a lightweight, high-performance, and extensible WebAssembly runtime for cloud native, edge, and decentralized applications.")?;
    writer.add_file("doc_2", b"RAG (Retrieval-Augmented Generation) optimizes the output of a large language model, by referencing an authoritative knowledge base outside of its training data sources.")?;
    writer.add_file("doc_3", b"Poincare embeddings represent hierarchical data in non-Euclidean hyperbolic space, preserving semantic structures more efficiently than flat Euclidean space.")?;
    writer.save(&archive_path)?;

    println!("📖 Loading archive in BetaReader...");
    let reader = BetaReader::open(&archive_path)?;

    println!("🧠 Setting up Poincare Semantic Vector Index (dimension=3)...");
    let mut index = VectorIndex::new(3);
    // Let's insert document vectors
    index.insert("doc_1", vec![0.1, 0.2, -0.1]); // WASM Edge
    index.insert("doc_2", vec![-0.5, 0.4, 0.2]); // RAG
    index.insert("doc_3", vec![0.8, -0.1, 0.0]); // Poincaré

    // Simulate user query for "semantic models" (close to doc_3 Poincaré)
    let query_vector = vec![0.75, -0.05, 0.05];
    println!(
        "🔍 Searching Poincare space for closest semantic matches to query vector {:?}",
        query_vector
    );

    let matches = index.search_poincare(&query_vector, 2);
    for (i, m) in matches.iter().enumerate() {
        println!(
            "   [{}] Match: '{}', Score (Hyperbolic Distance): {:.4}",
            i + 1,
            m.file_id,
            m.score
        );

        // Retrieve document contents from the archive
        let doc_content = reader.read_file(&m.file_id)?;
        let text = String::from_utf8(doc_content)?;
        println!("       Content: \"{}\"", text);
    }

    println!("✅ [WASI Edge RAG] Pipeline execution finished successfully!");
    Ok(())
}
