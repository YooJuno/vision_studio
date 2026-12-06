#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <functional>
#include <cstdlib>
#include <limits>
#include <queue>
#include <tuple>
#include <vector>

#ifdef _WIN32
#define STUDIO_KERNEL extern "C" __declspec(dllexport)
#else
#define STUDIO_KERNEL extern "C" __attribute__((visibility("default")))
#endif

namespace {
constexpr double Infinity = std::numeric_limits<double>::infinity();
constexpr int MaxCells = 4'000'000;

bool ValidGrid(int width, int height) {
  return width > 0 && height > 0 && std::int64_t(width) * height <= MaxCells;
}

bool Inside(int x, int y, int width, int height) {
  return x >= 0 && x < width && y >= 0 && y < height;
}

double IoU(const double* a, const double* b) {
  const double x = std::min(a[2], b[2]) - std::max(a[0], b[0]);
  const double y = std::min(a[3], b[3]) - std::max(a[1], b[1]);
  if (x <= 0 || y <= 0) return 0;
  const double intersection = x * y;
  const double area = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]);
  return intersection / (area - intersection);
}

// Dummy columns prioritize the number of feasible assignments, then their cost.
void OptimalAssignment(const double* cost, int rows, int columns, std::int32_t* assignment) {
  const int total = columns + rows;
  const double penalty = rows + 1.;
  std::vector<double> row_potential(rows + 1), column_potential(total + 1);
  std::vector<int> owner(total + 1), predecessor(total + 1);
  std::vector<double> slack(total + 1);
  std::vector<unsigned char> used(total + 1);
  for (int row = 1; row <= rows; ++row) {
    owner[0] = row;
    int column = 0;
    std::fill(slack.begin(), slack.end(), Infinity);
    std::fill(used.begin(), used.end(), 0);
    do {
      used[column] = 1;
      const int current = owner[column];
      int next_column = 0;
      double delta = Infinity;
      for (int candidate = 1; candidate <= total; ++candidate) {
        if (used[candidate]) continue;
        double value = candidate <= columns ? cost[(current - 1) * columns + candidate - 1] : penalty;
        if (!std::isfinite(value)) value = penalty * penalty;
        const double reduced = value - row_potential[current] - column_potential[candidate];
        if (reduced < slack[candidate]) {
          slack[candidate] = reduced;
          predecessor[candidate] = column;
        }
        if (slack[candidate] < delta) {
          delta = slack[candidate];
          next_column = candidate;
        }
      }
      for (int candidate = 0; candidate <= total; ++candidate) {
        if (used[candidate]) {
          row_potential[owner[candidate]] += delta;
          column_potential[candidate] -= delta;
        } else {
          slack[candidate] -= delta;
        }
      }
      column = next_column;
    } while (owner[column]);
    while (column) {
      const int previous = predecessor[column];
      owner[column] = owner[previous];
      column = previous;
    }
  }
  for (int column = 1; column <= columns; ++column) {
    const int row = owner[column] - 1;
    if (row >= 0 && std::isfinite(cost[row * columns + column - 1])) assignment[row] = column - 1;
  }
}
} // namespace

STUDIO_KERNEL int studio_kernel_version() { return 1; }

STUDIO_KERNEL int studio_match_2d(const double* tracks, const std::int32_t* track_classes, int rows,
                                  const double* detections, const std::int32_t* detection_classes, int columns,
                                  double threshold, int optimal, std::int32_t* assignment) {
  if (!tracks || !track_classes || !detections || !detection_classes || !assignment ||
      rows <= 0 || rows > 1024 || columns <= 0 || columns > 1024 ||
      !std::isfinite(threshold) || threshold <= 0 || threshold > 1) return -1;
  try {
    std::fill_n(assignment, rows, -1);
    std::vector<double> costs;
    if (optimal) costs.assign(std::size_t(rows) * columns, Infinity);
    std::vector<std::tuple<double, int, int>> edges;
    for (int row = 0; row < rows; ++row) {
      for (int column = 0; column < columns; ++column) {
        if (track_classes[row] != detection_classes[column]) continue;
        const double overlap = IoU(tracks + row * 4, detections + column * 4);
        if (overlap >= threshold) {
          const double cost = 1. - overlap;
          if (optimal) costs[row * columns + column] = cost;
          else edges.emplace_back(cost, row, column);
        }
      }
    }
    if (optimal) {
      OptimalAssignment(costs.data(), rows, columns, assignment);
    } else {
      std::sort(edges.begin(), edges.end());
      std::vector<unsigned char> taken(columns);
      for (const auto& [cost, row, column] : edges) {
        if (assignment[row] >= 0 || taken[column]) continue;
        assignment[row] = column;
        taken[column] = 1;
      }
    }
    return 0;
  } catch (...) {
    return -2;
  }
}

// Center and size measurements are independent, so the 8x8 covariance stays
// block diagonal after reordering the four independent position/velocity pairs.
STUDIO_KERNEL int studio_kalman_predict(double* state, double* covariance, double dt) {
  if (!state || !covariance || !std::isfinite(dt) || dt < 0) return -1;
  const double t2 = dt * dt;
  const double position_noise = 625. * t2 * t2;
  const double mixed_noise = 1250. * t2 * dt;
  const double velocity_noise = 2500. * t2;
  for (int i = 0; i < 4; ++i) {
    const int v = i + 4;
    auto& p00 = covariance[i * 8 + i];
    auto& p01 = covariance[i * 8 + v];
    auto& p10 = covariance[v * 8 + i];
    auto& p11 = covariance[v * 8 + v];
    state[i] += dt * state[v];
    p00 += dt * (p01 + p10) + t2 * p11 + position_noise;
    p01 += dt * p11 + mixed_noise;
    p10 += dt * p11 + mixed_noise;
    p11 += velocity_noise;
  }
  return 0;
}

STUDIO_KERNEL int studio_kalman_correct(double* state, double* covariance, const double* measurement) {
  if (!state || !covariance || !measurement) return -1;
  constexpr double noise = 4.;
  for (int i = 0; i < 4; ++i) {
    const int v = i + 4;
    auto& p00 = covariance[i * 8 + i];
    auto& p01 = covariance[i * 8 + v];
    auto& p10 = covariance[v * 8 + i];
    auto& p11 = covariance[v * 8 + v];
    const double s = p00 + noise;
    const double gain_position = p00 / s;
    const double gain_velocity = p10 / s;
    const double innovation = measurement[i] - state[i];
    state[i] += gain_position * innovation;
    state[v] += gain_velocity * innovation;
    const double residual = 1. - gain_position;
    const double cross_noise = gain_position * gain_velocity * noise;
    // Joseph form keeps the measurement update stable for small frame intervals.
    p11 += gain_velocity * (gain_velocity * s - p01 - p10);
    p01 = residual * (p01 - gain_velocity * p00) + cross_noise;
    p10 = residual * (p10 - gain_velocity * p00) + cross_noise;
    p00 = residual * residual * p00 + gain_position * gain_position * noise;
  }
  return 0;
}

STUDIO_KERNEL int studio_carve_rays(std::int8_t* cells, int width, int height,
                                    const std::int32_t* starts, const std::int32_t* ends, int count) {
  if (!cells || !starts || !ends || !ValidGrid(width, height) || count < 0 || count > 200'000) return -1;
  for (int i = 0; i < count; ++i) {
    if (!Inside(starts[2*i], starts[2*i + 1], width, height) ||
        !Inside(ends[2*i], ends[2*i + 1], width, height)) return -1;
  }
  for (int i = 0; i < count; ++i) {
    int x = starts[2*i], y = starts[2*i + 1];
    const int end_x = ends[2*i], end_y = ends[2*i + 1];
    const int dx = std::abs(end_x - x), dy = -std::abs(end_y - y);
    const int step_x = x < end_x ? 1 : -1, step_y = y < end_y ? 1 : -1;
    int error = dx + dy;
    for (;;) {
      auto& cell = cells[y * width + x];
      if (cell == 100) break;
      cell = 0;
      if (x == end_x && y == end_y) break;
      const int twice = 2 * error;
      if (twice >= dy) { error += dy; x += step_x; }
      if (twice <= dx) { error += dx; y += step_y; }
    }
  }
  return 0;
}

// Route indices use x-fastest order. Return 0 for no route, 1 for success, 2 for budget.
STUDIO_KERNEL int studio_astar(const std::uint8_t* blocked, int width, int height,
                              int start_x, int start_y, int goal_x, int goal_y, int budget,
                              std::int32_t* route, int* route_count, int* expanded, double* length) {
  if (!blocked || !route || !route_count || !expanded || !length || !ValidGrid(width, height) ||
      !Inside(start_x, start_y, width, height) || !Inside(goal_x, goal_y, width, height) ||
      budget <= 0 || budget > 1'000'000) return -1;
  *route_count = *expanded = 0;
  *length = 0;
  try {
    const auto start = start_y * width + start_x;
    const auto goal = goal_y * width + goal_x;
    if (blocked[start] || blocked[goal]) return 0;
    const auto count = std::size_t(width) * height;
    std::vector<double> costs(count, Infinity);
    std::vector<std::int32_t> parent(count, -1);
    std::vector<unsigned char> closed(count);
    using Candidate = std::tuple<double, double, int, int>;
    std::priority_queue<Candidate, std::vector<Candidate>, std::greater<Candidate>> queue;
    const auto heuristic = [&](int x, int y) { return std::hypot(x - goal_x, y - goal_y); };
    queue.emplace(heuristic(start_x, start_y), 0., start_x, start_y);
    costs[start] = 0;
    const std::array<std::array<int, 2>, 8> directions{{
      {1, 0}, {-1, 0}, {0, 1}, {0, -1}, {1, 1}, {1, -1}, {-1, 1}, {-1, -1}
    }};
    while (!queue.empty() && *expanded < budget) {
      const auto [priority, distance, x, y] = queue.top();
      queue.pop();
      const auto current = y * width + x;
      if (closed[current]) continue;
      closed[current] = 1;
      ++*expanded;
      if (current == goal) {
        *length = distance;
        for (int position = goal; position != -1; position = parent[position]) {
          if (*route_count >= budget) return -2;
          route[(*route_count)++] = position;
        }
        std::reverse(route, route + *route_count);
        return 1;
      }
      for (const auto& [dx, dy] : directions) {
        const int next_x = x + dx, next_y = y + dy;
        if (!Inside(next_x, next_y, width, height)) continue;
        const auto next = next_y * width + next_x;
        if (blocked[next] || (dx && dy && (blocked[y * width + next_x] || blocked[next_y * width + x]))) continue;
        const double candidate = distance + (dx && dy ? std::sqrt(2.) : 1.);
        if (candidate >= costs[next]) continue;
        costs[next] = candidate;
        parent[next] = current;
        queue.emplace(candidate + heuristic(next_x, next_y), candidate, next_x, next_y);
      }
    }
    return queue.empty() ? 0 : 2;
  } catch (...) {
    return -2;
  }
}
