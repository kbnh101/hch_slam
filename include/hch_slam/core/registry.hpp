#pragma once

#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace hch
{
/**
 * Name -> factory map for one interface. Implementations are selected by name from the
 * `component.*` parameters, so swapping an implementation is a config change:
 *
 *   Registry<IResidualBuilder, const SystemParams&>::Instance().Register(
 *       "my_residual", [](const SystemParams& p) { return std::make_unique<MyResidual>(p.match); });
 *   // config: component.residual: my_residual
 */
template <typename Interface, typename... Args>
class Registry
{
public:
    using Creator = std::function<std::unique_ptr<Interface>(Args...)>;

    static Registry& Instance()
    {
        static Registry r;
        return r;
    }

    /// Registers (or replaces) an implementation.
    void Register(const std::string& name, Creator creator)
    {
        std::lock_guard<std::mutex> lock(mutex_);
        creators_[name] = std::move(creator);
    }

    bool Contains(const std::string& name) const
    {
        std::lock_guard<std::mutex> lock(mutex_);
        return creators_.count(name) > 0;
    }

    std::vector<std::string> Names() const
    {
        std::lock_guard<std::mutex> lock(mutex_);
        std::vector<std::string> out;
        for (const auto& kv : creators_)
            out.push_back(kv.first);
        return out;
    }

    /// Throws std::invalid_argument for an unknown name (listing the registered ones).
    std::unique_ptr<Interface> Create(const std::string& kind, const std::string& name, Args... args) const
    {
        Creator c;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            auto it = creators_.find(name);
            if (it != creators_.end())
                c = it->second;
        }
        if (!c)
        {
            std::ostringstream msg;
            msg << "unknown " << kind << " implementation '" << name << "' (registered:";
            for (const auto& n : Names())
                msg << ' ' << n;
            msg << ')';
            throw std::invalid_argument(msg.str());
        }
        return c(std::forward<Args>(args)...);
    }

private:
    Registry() = default;
    mutable std::mutex mutex_;
    std::map<std::string, Creator> creators_;
};

}  // namespace hch
