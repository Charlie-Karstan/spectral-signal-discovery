#include "research_io.hpp"
#include "ssd/finance.hpp"
#include "ssd/spectral.hpp"
#include "ssd/statistics.hpp"

#include <array>
#include <iostream>
#include <sstream>
#include <vector>

using namespace ssd;
using Eigen::Index;

namespace {

struct DailyReturns {
    std::vector<std::string> names;
    std::vector<int> dates;
    Matrix returns;
};

DailyReturns readDailyReturns(const std::filesystem::path& path) {
    std::ifstream input(path);
    if (!input) {
        throw std::runtime_error("Unable to read " + path.string());
    }
    std::string line, field;
    if (!std::getline(input, line)) {
        throw std::runtime_error("Empty returns CSV");
    }
    std::istringstream header(line);
    if (!std::getline(header, field, ',') || field != "date") {
        throw std::runtime_error("Returns CSV must begin with a date column");
    }
    DailyReturns data;
    while (std::getline(header, field, ',')) {
        if (field.empty() || field.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_") !=
                             std::string::npos) {
            throw std::runtime_error("Returns CSV contains an invalid industry name");
        }
        data.names.push_back(field);
    }
    if (data.names.empty()) {
        throw std::runtime_error("Returns CSV must have industry columns");
    }
    std::vector<double> values;
    while (std::getline(input, line)) {
        std::istringstream row(line);
        std::getline(row, field, ',');
        data.dates.push_back(research::integer<int>(field));
        const auto start = values.size();
        while (std::getline(row, field, ',')) {
            values.push_back(research::real(field));
        }
        if (values.size() - start != data.names.size() || line.back() == ',') {
            throw std::runtime_error("Jagged returns CSV on date " + std::to_string(data.dates.back()));
        }
    }
    if (input.bad() || values.empty()) {
        throw std::runtime_error("Incomplete returns CSV");
    }
    using RowMajorMatrix = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
    data.returns = Eigen::Map<const RowMajorMatrix>(values.data(), data.dates.size(), data.names.size());
    return data;
}

struct Fold {
    const char* name;
    int validation_start;
    int test_start;
    int test_end;
};

struct Spec {
    const char* name;
    Index rank;
    double threshold;
    double p_value;
};

constexpr double missing = std::numeric_limits<double>::quiet_NaN();

struct Outputs {
    std::ofstream metrics;
    std::ofstream components;
    std::ofstream industries;
    std::ofstream splits;
};

void runFold(const Fold& fold, const ForecastPanel& panel, const std::vector<std::string>& names,
             Index draws, std::uint64_t seed, double alpha, Outputs& out) {
    const auto split = splitForecastPanel(panel, 20000101, fold.validation_start, fold.test_start, fold.test_end);
    const auto reportSlice = [&](const char* name, RowSlice rows) {
        const auto last = rows.start + rows.size - 1;
        out.splits << fold.name << ',' << name << ',' << rows.size << ',' << panel.origin[rows.start]
                   << ',' << panel.origin[last] << ',' << panel.target_end[last] << '\n';
    };
    reportSlice("train", split.train);
    reportSlice("validation", split.validation);
    reportSlice("test", split.test);

    const Matrix x = panel.x.middleRows(split.train.start, split.train.size);
    const Matrix y = panel.y.middleRows(split.train.start, split.train.size);
    const Matrix xv = panel.x.middleRows(split.validation.start, split.validation.size);
    const Matrix yv = panel.y.middleRows(split.validation.start, split.validation.size);
    const Matrix xt = panel.x.middleRows(split.test.start, split.test.size);
    const Matrix yt = panel.y.middleRows(split.test.start, split.test.size);

    const auto bx = factorCcaPanel(x);
    const auto by = factorCcaPanel(y);
    const auto fit = recoverCca(bx, by, thinSVD(bx.q.transpose() * by.q));
    const auto& s = fit.model.correlations;
    const double edge = WachterLaw(x.rows(), x.cols(), y.cols()).singularEdge();
    const auto gaussian = gaussianNull({x.rows(), x.cols(), y.cols(), draws, seed}).maxima;
    const auto shifts = circularShiftMaxima(bx, by, draws, seed + 1);
    const double gaussian_critical = maxCriticalValue(gaussian, alpha);
    const double shift_critical = maxCriticalValue(shifts, alpha);
    const std::array specs{
        Spec{"mean", 0, missing, missing},
        Spec{"unfiltered", s.size(), missing, missing},
        Spec{"wachter", retainedRank(s, edge), edge, missing},
        Spec{"gaussian_mc", retainedRank(s, gaussian_critical), gaussian_critical, monteCarloP(s(0), gaussian)},
        Spec{"shift_mc", retainedRank(s, shift_critical), shift_critical, monteCarloP(s(0), shifts)}
    };

    const Vector validation_s = pairedCorrelations(fit.model.transformX(xv), fit.model.transformY(yv));
    const Vector test_s = pairedCorrelations(fit.model.transformX(xt), fit.model.transformY(yt));
    const auto baseline = fitCcaForecast(fit, y, 0);
    const double baseline_mse = meanSquaredError(yt, baseline.predict(xt));
    for (Index i = 0; i < s.size(); ++i) {
        out.components << fold.name << ',' << i + 1 << ',' << s(i) << ',';
        research::optionalNumber(out.components, validation_s(i));
        out.components << ',';
        research::optionalNumber(out.components, test_s(i));
        out.components << ',' << (s(i) > edge) << ',' << (s(i) > gaussian_critical)
                       << ',' << (s(i) > shift_critical) << '\n';
    }

    const auto report = [&](const Spec& spec, const LinearForecast& model, double penalty) {
        const Matrix prediction = model.predict(xt);
        const double mse = meanSquaredError(yt, prediction);
        const Vector correlations = pairedCorrelations(yt, prediction);
        double total = 0.0;
        Index valid = 0;
        for (Index j = 0; j < yt.cols(); ++j) {
            const double error = (yt.col(j) - prediction.col(j)).squaredNorm();
            const double base_error = (yt.col(j).array() - baseline.intercept(j)).matrix().squaredNorm();
            out.industries << fold.name << ',' << spec.name << ',' << names[j] << ','
                           << error / yt.rows() << ',';
            research::optionalNumber(out.industries, 1.0 - error / base_error);
            out.industries << ',';
            research::optionalNumber(out.industries, correlations(j));
            out.industries << '\n';
            if (std::isfinite(correlations(j))) {
                total += correlations(j);
                ++valid;
            }
        }
        out.metrics << fold.name << ',' << spec.name << ',';
        if (spec.rank >= 0) {
            out.metrics << spec.rank;
        }
        out.metrics << ',' << s(0) << ',';
        research::optionalNumber(out.metrics, spec.threshold);
        out.metrics << ',';
        research::optionalNumber(out.metrics, spec.p_value);
        out.metrics << ',';
        research::optionalNumber(out.metrics, penalty);
        out.metrics << ',' << meanSquaredError(yv, model.predict(xv)) << ','
                    << mse << ',' << 1.0 - mse / baseline_mse << ',';
        if (valid > 0) {
            out.metrics << total / valid;
        }
        out.metrics << '\n';
    };
    for (const auto& spec : specs) {
        report(spec, fitCcaForecast(fit, y, spec.rank), missing);
    }

    double best_mse = std::numeric_limits<double>::infinity();
    double best_penalty = 0.0;
    LinearForecast best;
    for (double penalty : {0.001, 0.01, 0.1, 1.0, 10.0, 100.0}) {
        auto ridge = fitRidgeForecast(x, y, penalty);
        const auto validation_mse = meanSquaredError(yv, ridge.predict(xv));
        if (validation_mse < best_mse) {
            best_mse = validation_mse;
            best_penalty = penalty;
            best = std::move(ridge);
        }
    }
    report({"ridge", -1, missing, missing}, best, best_penalty);
    std::cout << fold.name << " complete (" << split.train.size << " training origins)\n" << std::flush;
}

} // namespace

int main(int argc, char** argv) try {
    if (argc < 3 || argc > 6) {
        std::cerr << "Usage: ssd_finance RETURNS.csv OUTPUT_DIR [DRAWS=199] [SEED=719] [ALPHA=0.05]\n";
        return 2;
    }
    const auto draws = argc > 3 ? research::integer<Index>(argv[3]) : 199;
    const auto seed = argc > 4 ? research::integer<std::uint64_t>(argv[4]) : 719;
    const auto alpha = argc > 5 ? research::real(argv[5]) : 0.05;
    if (draws <= 0 || alpha <= 0.0 || alpha >= 1.0) {
        throw std::invalid_argument("Use positive draws and alpha strictly between zero and one");
    }
    const DailyReturns data = readDailyReturns(argv[1]);
    const ForecastPanel panel = makeForecastPanel(data.dates, data.returns, 5, 5, 20);
    const std::filesystem::path directory(argv[2]);
    Outputs out{research::csv(directory, "finance_metrics.csv"),
                research::csv(directory, "finance_components.csv"),
                research::csv(directory, "finance_industries.csv"),
                research::csv(directory, "finance_splits.csv")};
    out.metrics << "fold,model,retained_rank,training_top_s,threshold_s,global_p,ridge_penalty,"
                   "validation_mse,test_mse,test_oos_r2,mean_test_forecast_correlation\n";
    out.components << "fold,component,training_s,validation_correlation,test_correlation,"
                       "wachter_retained,gaussian_mc_retained,shift_mc_retained\n";
    out.industries << "fold,model,industry,test_mse,test_oos_r2,test_forecast_correlation\n";
    out.splits << "fold,partition,rows,first_origin,last_origin,last_target_end\n";
    runFold({"2013-2016", 20100101, 20130101, 20170101}, panel, data.names, draws, seed, alpha, out);
    runFold({"2017-2020", 20140101, 20170101, 20210101}, panel, data.names, draws, seed + 2, alpha, out);
    runFold({"2021-2025", 20180101, 20210101, 20260101}, panel, data.names, draws, seed + 4, alpha, out);
    return 0;
} catch (const std::exception& e) {
    std::cerr << "Finance experiment failed: " << e.what() << '\n';
    return 1;
}
