#pragma once

#include "ssd/cca.hpp"

#include <filesystem>
#include <optional>
#include <span>
#include <string>

namespace ssd {

struct ReportOptions {
  bool summary = false;
  bool spectrum = false;
  bool directions = false;
  bool scores = false;
};

enum class SelectionMethod { none, wachter, monte_carlo };

struct ReportPanel {
  Eigen::Index features;
  std::span<const std::string> names = {};
  const Matrix* observations = nullptr;
  const Matrix* scores = nullptr; // Precomputed scores in spectrum order, if available.
};

struct ReportData {
  const Vector& correlations;
  Eigen::Index observations;
  ReportPanel x;
  ReportPanel y;
  SelectionMethod method = SelectionMethod::none;
  std::optional<double> threshold = {}; // Retain every component when absent.
  std::optional<double> global_p = {};
  std::optional<double> fit_ms = {};
  const CcaModel* model = nullptr;
  bool randomized = false;
};

// Only the requested CSVs are written. The inputs are borrowed for this call.
void writeReport(const std::filesystem::path& directory, const ReportData& data,
                 ReportOptions options = {});

} // namespace ssd
