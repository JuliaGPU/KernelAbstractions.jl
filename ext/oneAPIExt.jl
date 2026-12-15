module oneAPIExt

import KernelAbstractions
import oneAPI

KernelAbstractions.fold_threshold(::oneAPI.oneAPIBackend) = 16
KernelAbstractions.supports_preallocated_tape(::oneAPI.oneAPIBackend) = true

end
