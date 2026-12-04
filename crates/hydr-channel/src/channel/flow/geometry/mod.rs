mod definition;
#[cfg(test)]
pub(in crate::channel::flow) mod fixture;
mod surveyed;
mod surveyed_config;
mod tensor;

pub use definition::{
    ChannelGeometry, SurveyedChannelCell, TrapezoidalChannelCell, TriangularChannelCell,
};
pub(in crate::channel::flow) use surveyed::{SurveyedGeometry, section_error};
pub use surveyed_config::ChannelSurveyedConfig;
pub(in crate::channel::flow) use tensor::{
    TensorGeometry, TrapezoidalGeometry, TriangleGeometry,
};
