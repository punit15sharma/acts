// This file is part of the Acts project.
//
// Copyright (C) 2022 CERN for the benefit of the Acts project
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

#include "ActsExamples/TrackFinding/HitSearchMLAlgorithm.hpp"
#include "ActsExamples/Framework/WhiteBoard.hpp"

ActsExamples::HitSearchMLAlgorithm::HitSearchMLAlgorithm(
    ActsExamples::HitSearchMLAlgorithm::Config cfg,
    Acts::Logging::Level lvl)
    : ActsExamples::IAlgorithm("HitSearchMLAlgorithm", lvl),
      m_cfg(std::move(cfg)),
      m_env(ORT_LOGGING_LEVEL_WARNING, "MLDetectorClassifier"),
      m_NNDetectorClassifier(m_env, m_cfg.NNDetectorClassifier.c_str()),
      m_NNHitPredictor(m_env, m_cfg.NNHitPredictor.c_str()) {
  if (m_cfg.inputSeeds.empty()) {
    throw std::invalid_argument("Missing seeds input collection");
  }
  if (m_cfg.outputTracks.empty()) {
    throw std::invalid_argument("Missing tracks output collection");
  }
  if (m_cfg.NNDetectorClassifier.empty()) {
    throw std::invalid_argument("Missing NNDetectorClassifier model path");
  }
  if (m_cfg.NNHitPredictor.empty()) {
    throw std::invalid_argument("Missing NNHitPredictor model path");
  }
}

ActsExamples::ProcessCode ActsExamples::HitSearchMLAlgorithm::execute(const AlgorithmContext& ctx){

   // Read in container of seeds
   // const auto& seeds = ctx.eventStore.get<SimSeedContainer>(m_cfg.inputSeeds);
  // test input
  std::vector<float> testSeed = {0.1,0.2,0.3,0.1,0.2,0.3,0.1,0.2,0.3};
  auto testOHE = m_NNDetectorClassifier.predictVolumeAndLayer(testSeed);
  testSeed.insert(testSeed.end(), testOHE.begin(), testOHE.end());
  auto predHitCoordinate = m_NNHitPredictor.PredictHitCoordinate(testSeed);

  ACTS_VERBOSE("Predicted hit coordinate: (" << predHitCoordinate[0] << ", " 
               << predHitCoordinate[1] << ", " << predHitCoordinate[2] << ")");

  return ActsExamples::ProcessCode::SUCCESS;
}
