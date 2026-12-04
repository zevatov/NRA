pub mod http_reader;
#[allow(deprecated)]
pub use http_reader::HttpReader;
pub mod http_stream;
pub use http_stream::HttpRandomAccess;
