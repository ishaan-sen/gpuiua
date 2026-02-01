#!/usr/bin/env python3
import sys

with open(sys.argv[1], 'r') as f:
    lines = f.readlines()

output = []
in_func = False
gpu_buffers = {}  # var -> (type, is_written_by_gpu)

for i, line in enumerate(lines):
    # Track when we enter the function
    if 'func.func @f()' in line:
        in_func = True
    
    # Detect memref.alloc that will be used by GPU
    if in_func and 'memref.alloc()' in line and 'memref<20x' in line:
        # Extract variable name and type
        import re
        match = re.match(r'\s*(%\w+) = memref\.alloc.*: (memref<\d+xi\d+>)', line)
        if match:
            var = match.group(1)
            mtype = match.group(2)
            
            # Check if this buffer is written by GPU (not just read)
            is_output = False
            for j in range(i+1, min(i+10, len(lines))):
                if f'args(' in lines[j] and var in lines[j]:
                    # Check if it's the last argument (output)
                    if lines[j].rstrip().endswith(f'{var} : {mtype})'):
                        is_output = True
                    break
            
            gpu_buffers[var] = (mtype, is_output)
    
    # Replace alloc with GPU alloc
    replaced = False
    for var, (mtype, is_output) in gpu_buffers.items():
        if f'{var} = memref.alloc()' in line:
            indent = line[:len(line) - len(line.lstrip())]
            output.append(f'{indent}{var}_cpu = memref.alloc() {{alignment = 64 : i64}} : {mtype}\n')
            output.append(f'{indent}{var}_gpu = gpu.alloc() : {mtype}\n')
            if not is_output:
                output.append(f'{indent}gpu.memcpy {var}_gpu, {var}_cpu : {mtype}, {mtype}\n')
            replaced = True
            break
    
    if replaced:
        continue
    
    # Replace in launch_func
    for var in gpu_buffers:
        if 'gpu.launch_func' in line and f'{var} :' in line:
            line = line.replace(f'{var} :', f'{var}_gpu :')
    
    # Add copy-back before scf.for
    if 'scf.for' in line:
        indent = line[:len(line) - len(line.lstrip())]
        for var, (mtype, is_output) in gpu_buffers.items():
            if is_output:
                output.append(f'{indent}gpu.memcpy {var}_cpu, {var}_gpu : {mtype}, {mtype}\n')
                output.append(f'{indent}gpu.dealloc {var}_gpu : {mtype}\n')
    
    # Replace loads with _cpu
    for var in gpu_buffers:
        if 'memref.load' in line and f'{var}[' in line:
            line = line.replace(f'{var}[', f'{var}_cpu[')
    
    output.append(line)

with open(sys.argv[2], 'w') as f:
    f.writelines(output)
