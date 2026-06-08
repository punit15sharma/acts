// This file is part of the Acts project.
//
// Copyright (C) 2022 CERN for the benefit of the Acts project
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

#pragma once

#include "ActsPlugins/Onnx/MLHitSearch.hpp"
#include "ActsExamples/EventData/ProtoTrack.hpp"
#include "ActsExamples/EventData/SimSeed.hpp"
#include "ActsExamples/EventData/SimSpacePoint.hpp"
#include "ActsExamples/EventData/Track.hpp"
#include "ActsExamples/Framework/DataHandle.hpp"
#include "ActsExamples/Framework/IAlgorithm.hpp"

#include <string>
#include <vector>
#include <memory>
#include <onnxruntime_cxx_api.h>

namespace ActsExamples {

/// ML-based track finding using a single hit-predictor ONNX model.
///
/// Algorithm flow:
///  1. Read seeds (each containing 3 space points) and all space points
///  2. For each seed:
///     a. Extract the 3 seed space points, sorted by radius
///     b. Normalize coordinates using configured normalization constants
///     c. Run ONNX model to predict next hit position
///     d. Search for the nearest actual space point within the uncertainty window
///     e. If found: add to track, slide window, repeat from (c)
///     f. Stop when no nearby hit is found or past maxR
///  3. Output tracks with >= minHits as ProtoTrackContainer
class HitSearchMLAlgorithm final : public IAlgorithm {
 public:
  struct Config {
    /// Input seed collection (from seeding step)
    std::string inputSeeds;
    /// Input space point collections (all space points for nearest-neighbor search)
    std::vector<std::string> inputSpacePoints;
    /// Path to the single hit-predictor ONNX model
    std::string nnHitPredictor;
    /// (Optional) Input initial track parameters aligned with seeds.
    /// When provided, the algorithm will forward the parameters for each
    /// accepted prototrack so that a downstream track fitter (e.g. KF)
    /// can use them as starting parameters.
    std::string inputInitialTrackParameters;
    /// Output proto track collection
    std::string outputProtoTracks;
    /// (Optional) Output initial track parameters aligned with output proto
    /// tracks. Only produced when inputInitialTrackParameters is set.
    std::string outputInitialTrackParameters;

    /// Window size: number of hits used per prediction step.
    /// The model takes (windowSize-1) hits as input and predicts the next hit.
    int windowSize = 4;
    /// Minimum number of hits needed to accept a track
    int minHits = 5;
    /// Maximum number of extension steps per seed
    int maxExtensions = 20;
    /// Maximum consecutive misses before terminating track extension
    int maxMisses = 2;
    /// Uncertainty window for nearest-neighbor search (in mm)
    float uncertainty = 30.0f;
    /// Weights for the distance metric: d² = wXY*(dx²+dy²) + wZ*dz²
    float weightXY = 1.0f;
    float weightZ = 0.25f;
    /// Coordinate normalization constants (divide raw coords by these)
    float normX = 1050.0f;
    float normY = 1050.0f;
    float normZ = 3050.0f;
    /// Maximum transverse radius; stop extrapolating beyond this
    float maxR = 1100.0f;
    /// Stop extension when predicted radius does not exceed last hit radius times this
    /// factor (default 0.95). Lower values (e.g. 0.85) allow non-monotonic radius steps
    /// (barrel–endcap transitions).
    float outwardRadiusFraction = 0.95f;
    /// Maximum factor applied to uncertainty from eta-dependent scaling: unc is capped at
    /// this times uncBase (default 6). Lower values tighten search in forward regions.
    float uncertaintyEtaCap = 6.0f;
  };

  /// Construct the algorithm.
  HitSearchMLAlgorithm(Config cfg, Acts::Logging::Level lvl);

  /// Run the ML hit search for one event.
  ProcessCode execute(const AlgorithmContext& ctx) const final;

  /// Const access to the config
  const Config& config() const { return m_cfg; }

 private:
  Config m_cfg;

  // ONNX environment and model
  Ort::Env m_env;
  ActsPlugins::MLSimpleHitPredictor m_hitPredictor;

  // Data handles
  std::vector<std::unique_ptr<ReadDataHandle<SimSpacePointContainer>>>
      m_inputSpacePoints{};
  ReadDataHandle<SimSeedContainer> m_inputSeeds{this, "InputSeeds"};
  ReadDataHandle<TrackParametersContainer> m_inputInitialTrackParameters{
      this, "InputInitialTrackParameters"};
  WriteDataHandle<ProtoTrackContainer> m_outputProtoTracks{this,
                                                           "OutputProtoTracks"};
  WriteDataHandle<TrackParametersContainer> m_outputInitialTrackParameters{
      this, "OutputInitialTrackParameters"};
};

}  // namespace ActsExamples
