#ifndef DEBUG
#define DEBUG

#include "qlten/qlten.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <functional>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

using namespace qlten;
using lint = long unsigned int;

template<typename ElemT, typename QNT>
void PrintTensorInfo(const QLTensor<ElemT, QNT>& tensor,
                     const std::string& name = "Tensor") {
    using std::cout;
    using std::endl;

    cout << "\n========== " << name << " Information ==========" << endl;

    cout << "Rank                   : " << tensor.Rank() << endl;
    cout << "Shape                  : [";
    auto shape = tensor.GetShape();
    for (size_t i = 0; i < shape.size(); ++i) {
        if (i > 0) cout << " × ";
        cout << shape[i];
    }
    cout << "]" << endl;

    cout << "Total elements         : " << tensor.size() << endl;
    cout << "Is scalar              : " << (tensor.IsScalar() ? "Yes" : "No") << endl;
    cout << "Is default (empty)     : " << (tensor.IsDefault() ? "Yes" : "No") << endl;

    if (tensor.IsDefault()) {
        cout << "Tensor is default‑constructed – no further information." << endl;
        cout << "=====================================================" << endl;
        return;
    }

    cout << "Divergence             : " << tensor.Div() << endl;
    cout << "Sparsity (nonzeros/total): " << tensor.Sparsity() << endl;
    cout << "Number of QN blocks     : " << tensor.GetQNBlkNum() << endl;
    cout << "Actual stored elements  : " << tensor.GetActualDataSize() << endl;

    double mem_gb = tensor.GetRawDataMemUsage();
    cout << "Estimated raw data mem  : " << mem_gb << " GB" << endl;

    cout << "Has NaN                 : " << (tensor.HasNan() ? "Yes" : "No") << endl;

    const auto& indexes = tensor.GetIndexes();
    cout << "\n--- Index details ---" << endl;
    for (size_t i = 0; i < indexes.size(); ++i) {
        const auto& idx = indexes[i];
        cout << "Index " << i << ":" << endl;
        cout << "  Direction : " << (idx.GetDir() == qlten::TenIndexDirType::IN ? "IN" : "OUT") << endl;
        cout << "  Total dim  : " << idx.dim() << endl;

        size_t num_sectors = idx.GetQNSctNum();
        cout << "  QN sectors : " << num_sectors << endl;
        for (size_t j = 0; j < num_sectors; ++j) {
            const auto& sector = idx.GetQNSct(j);
            QNT qn = sector.GetQn();
            size_t deg = sector.GetDegeneracy();
            cout << "    [" << j << "] QN = " << qn << ", degeneracy = " << deg << endl;
        }
    }

    cout << "=====================================================" << endl;
}

template<typename ElemT, typename QNT>
bool CompareTensorNearMachinePrecision(
    const QLTensor<ElemT, QNT>& lhs,
    const QLTensor<ElemT, QNT>& rhs,
    const std::string& lhs_name = "lhs",
    const std::string& rhs_name = "rhs",
    const double rel_tol = 128.0 * std::numeric_limits<double>::epsilon(),
    const double abs_tol = 128.0 * std::numeric_limits<double>::epsilon()) {
    using std::cout;
    using std::endl;

    auto report_mismatch = [&](const std::string& msg) {
        cout << "\n[CompareTensorNearMachinePrecision] " << msg << endl;
    };

    auto report_and_fail = [&](const std::string& msg) {
        report_mismatch(msg);
        PrintTensorInfo(lhs, lhs_name);
        PrintTensorInfo(rhs, rhs_name);
        return false;
    };

    if (lhs.Rank() != rhs.Rank()) {
        return report_and_fail("Rank mismatch.");
    }
    if (lhs.GetShape() != rhs.GetShape()) {
        return report_and_fail("Shape mismatch.");
    }
    if (lhs.size() != rhs.size()) {
        return report_and_fail("Total element count mismatch.");
    }
    if (lhs.IsScalar() != rhs.IsScalar()) {
        return report_and_fail("IsScalar flag mismatch.");
    }
    if (lhs.IsDefault() != rhs.IsDefault()) {
        return report_and_fail("IsDefault flag mismatch.");
    }
    if (lhs.IsDefault()) {
        return true;
    }
    if (!(lhs.Div() == rhs.Div())) {
        return report_and_fail("Divergence mismatch.");
    }
    if (lhs.GetQNBlkNum() != rhs.GetQNBlkNum()) {
        return report_and_fail("QN block count mismatch.");
    }
    if (lhs.GetActualDataSize() != rhs.GetActualDataSize()) {
        return report_and_fail("Actual stored element count mismatch.");
    }
    if (lhs.HasNan() != rhs.HasNan()) {
        return report_and_fail("HasNaN flag mismatch.");
    }
    if (std::abs(lhs.Sparsity() - rhs.Sparsity()) > 0.0) {
        return report_and_fail("Sparsity mismatch.");
    }
    if (std::abs(lhs.GetRawDataMemUsage() - rhs.GetRawDataMemUsage()) > 0.0) {
        return report_and_fail("Estimated raw data memory mismatch.");
    }

    const auto& lhs_indexes = lhs.GetIndexes();
    const auto& rhs_indexes = rhs.GetIndexes();
    if (lhs_indexes.size() != rhs_indexes.size()) {
        return report_and_fail("Index count mismatch.");
    }
    for (size_t i = 0; i < lhs_indexes.size(); ++i) {
        const auto& li = lhs_indexes[i];
        const auto& ri = rhs_indexes[i];
        if (li.GetDir() != ri.GetDir()) {
            return report_and_fail("Index direction mismatch at leg " + std::to_string(i) + ".");
        }
        if (li.dim() != ri.dim()) {
            return report_and_fail("Index dimension mismatch at leg " + std::to_string(i) + ".");
        }
        if (li.GetQNSctNum() != ri.GetQNSctNum()) {
            return report_and_fail("Index QN-sector count mismatch at leg " + std::to_string(i) + ".");
        }
        for (size_t j = 0; j < li.GetQNSctNum(); ++j) {
            const auto& ls = li.GetQNSct(j);
            const auto& rs = ri.GetQNSct(j);
            if (!(ls.GetQn() == rs.GetQn())) {
                return report_and_fail("Index QN mismatch at leg " + std::to_string(i) +
                                       ", sector " + std::to_string(j) + ".");
            }
            if (ls.GetDegeneracy() != rs.GetDegeneracy()) {
                return report_and_fail("Index degeneracy mismatch at leg " + std::to_string(i) +
                                       ", sector " + std::to_string(j) + ".");
            }
        }
    }

    double max_abs_diff = 0.0;
    double max_allowed = 0.0;
    size_t mismatch_count = 0;
    std::vector<size_t> first_bad_coor;
    ElemT first_lhs = ElemT(0.0);
    ElemT first_rhs = ElemT(0.0);

    auto within_tol = [&](const ElemT& a, const ElemT& b, double* diff_out, double* tol_out) {
        const double diff = std::abs(a - b);
        const double scale = std::max({1.0, std::abs(a), std::abs(b)});
        const double tol = abs_tol + rel_tol * scale;
        *diff_out = diff;
        *tol_out = tol;
        return diff <= tol;
    };

    if (lhs.IsScalar()) {
        double diff = 0.0;
        double tol = 0.0;
        const ElemT a = ElemT(lhs());
        const ElemT b = ElemT(rhs());
        if (!within_tol(a, b, &diff, &tol)) {
            report_mismatch("Scalar element mismatch.");
            cout << "  lhs = " << a << endl;
            cout << "  rhs = " << b << endl;
            cout << "  |lhs-rhs| = " << diff << ", tolerance = " << tol << endl;
            PrintTensorInfo(lhs, lhs_name);
            PrintTensorInfo(rhs, rhs_name);
            return false;
        }
        return true;
    }

    const auto shape = lhs.GetShape();
    std::vector<size_t> coor(shape.size(), 0);
    std::function<void(size_t)> walk = [&](size_t depth) {
        if (depth == shape.size()) {
            const ElemT a = lhs.GetElem(coor);
            const ElemT b = rhs.GetElem(coor);
            double diff = 0.0;
            double tol = 0.0;
            const bool ok = within_tol(a, b, &diff, &tol);
            if (diff > max_abs_diff) {
                max_abs_diff = diff;
                max_allowed = tol;
            }
            if (!ok) {
                ++mismatch_count;
                if (first_bad_coor.empty()) {
                    first_bad_coor = coor;
                    first_lhs = a;
                    first_rhs = b;
                }
            }
            return;
        }
        for (size_t i = 0; i < shape[depth]; ++i) {
            coor[depth] = i;
            walk(depth + 1);
        }
    };
    walk(0);

    if (mismatch_count == 0) {
        return true;
    }

    std::ostringstream os;
    os << "Tensor elements mismatch. mismatch_count = " << mismatch_count;
    report_mismatch(os.str());
    cout << "  first mismatch coordinate = [";
    for (size_t i = 0; i < first_bad_coor.size(); ++i) {
        if (i > 0) cout << ", ";
        cout << first_bad_coor[i];
    }
    cout << "]" << endl;
    cout << "  " << lhs_name << " = " << first_lhs << endl;
    cout << "  " << rhs_name << " = " << first_rhs << endl;
    cout << "  max |lhs-rhs| observed = " << max_abs_diff << endl;
    cout << "  tolerance at max-diff sample = " << max_allowed << endl;
    cout << "  rel_tol = " << rel_tol << ", abs_tol = " << abs_tol << endl;
    PrintTensorInfo(lhs, lhs_name);
    PrintTensorInfo(rhs, rhs_name);
    return false;
}

template<typename ElemT, typename QNT>
void print_tensor_p(QLTensor<ElemT, QNT> A, int chi){
  for (lint p = 0; p < static_cast<lint>(chi); p++) {
    for (lint z = 0; z < static_cast<lint>(chi); z++) {
      for (lint x = 0; x < static_cast<lint>(chi); x++) {
        for (lint y = 0; y < static_cast<lint>(chi); y++) {
          std::complex<double> a = A({static_cast<size_t>(x), static_cast<size_t>(y),
                                      static_cast<size_t>(z), static_cast<size_t>(p)});
          std::cout << a << " ";
        }
        std::cout << std::endl;
      }
    }
  }
}

#endif
