#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <Windows.h>

#include "soak_checkpoint.h"

#include <array>
#include <chrono>
#include <optional>
#include <stdexcept>
#include <system_error>
#include <thread>
#include <utility>

namespace arcmesh {
namespace {

// Six explicit little-endian u64 fields: magic, protocol, target, completed,
// digest and FNV-1a checksum of the preceding bytes. Never serialize a struct.
using Record = std::array<unsigned char, 48>;
constexpr std::uint64_t magic = 0x4b50434b414f5355ULL;
constexpr std::uint64_t protocol = 1; // Change when fixture or step semantics change.

[[noreturn]] void fileError(const char* operation)
{
    const auto code = static_cast<int>(GetLastError());
    throw std::system_error(code, std::system_category(), operation);
}

class File {
public:
    explicit File(HANDLE handle) : handle_(handle) {}
    ~File()
    {
        if (valid()) {
            CloseHandle(handle_);
        }
    }
    File(const File&) = delete;
    File& operator=(const File&) = delete;
    File(File&& other) noexcept : handle_(std::exchange(other.handle_, INVALID_HANDLE_VALUE)) {}
    [[nodiscard]] bool valid() const { return handle_ != INVALID_HANDLE_VALUE; }
    [[nodiscard]] HANDLE get() const { return handle_; }

private:
    HANDLE handle_;
};

std::uint64_t checksum(const Record& bytes)
{
    std::uint64_t hash = 14695981039346656037ULL;
    for (std::size_t i = 0; i < 40; ++i) {
        hash = (hash ^ bytes[i]) * 1099511628211ULL;
    }
    return hash;
}

void put(Record& bytes, std::size_t offset, std::uint64_t value)
{
    for (std::size_t i = 0; i < 8; ++i) {
        bytes[offset + i] = static_cast<unsigned char>(value >> (i * 8));
    }
}

std::uint64_t get(const Record& bytes, std::size_t offset)
{
    std::uint64_t value = 0;
    for (std::size_t i = 0; i < 8; ++i) {
        value |= static_cast<std::uint64_t>(bytes[offset + i]) << (i * 8);
    }
    return value;
}

std::filesystem::path slotPath(const std::filesystem::path& directory, unsigned slot)
{
    return directory / (slot == 0 ? L"checkpoint-a.bin" : L"checkpoint-b.bin");
}

std::optional<SoakProgress> readSlot(const std::filesystem::path& path, std::uint32_t steps,
                                     unsigned& corruptSlots)
{
    const File file(CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ,
                                nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr));
    if (!file.valid()) {
        if (GetLastError() == ERROR_FILE_NOT_FOUND) {
            return std::nullopt;
        }
        fileError("Open GPU soak checkpoint");
    }
    Record bytes{};
    LARGE_INTEGER size{};
    DWORD read = 0;
    if (!GetFileSizeEx(file.get(), &size)) {
        fileError("Size GPU soak checkpoint");
    }
    if (size.QuadPart != bytes.size()) {
        ++corruptSlots;
        return std::nullopt;
    }
    if (!ReadFile(file.get(), bytes.data(), static_cast<DWORD>(bytes.size()), &read, nullptr)) {
        fileError("Read GPU soak checkpoint");
    }
    const auto completed = get(bytes, 24);
    if (read != bytes.size() || get(bytes, 40) != checksum(bytes) || get(bytes, 0) != magic) {
        ++corruptSlots;
        return std::nullopt;
    }
    if (get(bytes, 8) != protocol || get(bytes, 16) != steps) {
        throw std::runtime_error("GPU soak checkpoint protocol or target step count is incompatible.");
    }
    if (completed > steps) {
        ++corruptSlots;
        return std::nullopt;
    }
    return SoakProgress{static_cast<std::uint32_t>(completed), get(bytes, 32)};
}

void writeSlot(const std::filesystem::path& path, std::uint32_t steps, SoakProgress progress)
{
    auto temp = path;
    temp += L".tmp";
    Record bytes{};
    put(bytes, 0, magic);
    put(bytes, 8, protocol);
    put(bytes, 16, steps);
    put(bytes, 24, progress.completed);
    put(bytes, 32, progress.digest);
    put(bytes, 40, checksum(bytes));
    {
        const File file(CreateFileW(temp.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS,
                                    FILE_ATTRIBUTE_NORMAL, nullptr));
        if (!file.valid()) {
            fileError("Create GPU soak temporary checkpoint");
        }
        DWORD written = 0;
        if (!WriteFile(file.get(), bytes.data(), static_cast<DWORD>(bytes.size()), &written, nullptr)) {
            fileError("Write GPU soak checkpoint");
        }
        if (written != bytes.size()) {
            throw std::runtime_error("Short write to GPU soak checkpoint.");
        }
        if (!FlushFileBuffers(file.get())) {
            fileError("Flush GPU soak checkpoint");
        }
    }
    // Antivirus and indexing services can briefly hold the destination. Windows
    // refuses the replacement while that happens; retry long enough for a
    // transient scan to release it, but fail rather than stall the soak.
    for (unsigned attempt = 0;; ++attempt) {
        if (MoveFileExW(temp.c_str(), path.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
            return;
        }
        const auto code = static_cast<int>(GetLastError());
        if ((code != ERROR_ACCESS_DENIED && code != ERROR_SHARING_VIOLATION) || attempt == 19) {
            throw std::system_error(code, std::system_category(), "Commit GPU soak checkpoint");
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
}

} // namespace

struct SoakCheckpoint::State {
    std::filesystem::path directory;
    std::uint32_t steps;
    File lock;
    SoakProgress progress;
    unsigned nextSlot = 0;
    unsigned corruptSlots = 0;
};

SoakCheckpoint::SoakCheckpoint(const std::filesystem::path& directory, std::uint32_t steps, bool resume)
{
    if (!resume && !std::filesystem::create_directory(directory)) {
        throw std::runtime_error("GPU soak requires a new run directory or explicit --resume.");
    }
    File lock(CreateFileW((directory / L"worker.lock").c_str(), GENERIC_READ | GENERIC_WRITE,
                          0, nullptr, resume ? OPEN_EXISTING : CREATE_NEW, FILE_ATTRIBUTE_NORMAL, nullptr));
    if (!lock.valid()) {
        fileError("Lock GPU soak run");
    }
    state_.reset(new State{directory, steps, std::move(lock), {}});
    if (!resume) {
        save({});
        return;
    }
    bool found = false;
    for (unsigned slot = 0; slot < 2; ++slot) {
        const auto candidate = readSlot(slotPath(directory, slot), steps, state_->corruptSlots);
        if (candidate && (!found || candidate->completed > state_->progress.completed)) {
            found = true;
            state_->progress = *candidate;
            state_->nextSlot = 1 - slot;
        }
    }
    if (!found) {
        throw std::runtime_error("No valid GPU soak checkpoint to resume.");
    }
}

SoakCheckpoint::~SoakCheckpoint() = default;

SoakProgress SoakCheckpoint::progress() const { return state_->progress; }
unsigned SoakCheckpoint::corruptSlots() const { return state_->corruptSlots; }

void SoakCheckpoint::save(SoakProgress progress)
{
    writeSlot(slotPath(state_->directory, state_->nextSlot), state_->steps, progress);
    state_->nextSlot = 1 - state_->nextSlot;
    state_->progress = progress;
}

} // namespace arcmesh
