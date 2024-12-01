import numpy as np

def get12global_features(input_np, data_cut = 0.1):
    if(input_np.shape[1]%2 == 0):
        mid = input_np.shape[1]//2
        average_col = (input_np[:,mid]+input_np[:,mid-1])/2
        input_np = np.delete(input_np, [mid-1, mid], axis = 1)
        input_np = np.insert(input_np, mid-1, average_col, axis = 1)
    result_np = np.zeros((input_np.shape[0],12), dtype=np.float64)

    #Feature 1 to Feature 2 are used to recognize "indeterminacy" class of strain gauge status sequences
    # Feature 3 to Feature 7 are used to recognize "faulty" class of strain gauge status sequences
    # Feature 8 to Feature 12 are used to recognize "buckling" class of strain gauge status sequences

    # Feature 1 The difference between the maximum and minimum values
    result_np[:,0] = np.max(input_np, axis=1) - np.min(input_np, axis=1)
    # Feature 2 The maximum absolute value (Used to recognize "indeterminacy" class of strain gauge status sequences)
    result_np[:,1] = np.max(np.abs(input_np), axis=1)

    all_zeros = np.all(input_np == 0, axis=1)
    all_constant = np.all(input_np == input_np[:, [0]], axis=1)
    # Feature 3 Whether they are all zeros or constants
    result_np[:,2] = np.where(np.logical_or(all_zeros, all_constant), 1, 0)

    for index, row in enumerate(input_np):
        if len(row) <= 1:
            continue

        # Calculate the length of consecutive identical elements
        diffs = np.diff(row)
        runs = np.split(row, np.where(diffs != 0)[0] + 1)
        lengths = np.array([len(run) for run in runs if len(run) > 0])

        if lengths.size > 0:
            lengths = np.sort(lengths)[::-1]
            longest_run = lengths[0]
            second_longest_run = lengths[1] if len(lengths) > 1 else 0
            if longest_run > len(row) // 2 or second_longest_run > 10:
                # Feature 4 Whether they are repeatedly continuous multiples
                result_np[index,3] = 1

    min_val = np.min(input_np, axis=1, keepdims=True)
    max_val = np.max(input_np, axis=1, keepdims=True)
    range_val = max_val - min_val
    range_val[range_val == 0] = 1  # To avoid division by zero
    normalized_np = (input_np - min_val) / range_val
    diffs = np.abs(np.diff(normalized_np, axis=1))
    # Feature 5 maximum one-step change
    result_np[:, 4] = np.max(diffs, axis=1)



    ar_norm = np.linspace(0, 2, normalized_np.shape[1])
    mid = normalized_np.shape[1]//2
    ar_up = np.linspace(0, 1, mid+1)
    ar_down = np.linspace(1, 0, mid + 1)
    for index in range(normalized_np.shape[0]):
        y_t = normalized_np[index]
        y_up = y_t[:mid + 1]
        y_down = y_t[mid:]
        # Fifth-order fitting for the loading and unloading processes
        z5up = np.polyfit(ar_up, y_up, 5)
        p5up = np.poly1d(z5up)
        z5down = np.polyfit(ar_down, y_down, 5)
        p5down = np.poly1d(z5down)
        # Variance
        y_fit_up = p5up(ar_up)
        var1 = np.std(y_up - y_fit_up)
        y_fit_down = p5down(ar_down)
        var2 = np.std(y_down - y_fit_down)
        # Feature 6 Loading segment 5th-degree fitting variance
        result_np[index, 5] = var1
        # Feature 7 Unloading segment 5th-degree fitting variance
        result_np[index, 6] = var2
        # Overall data 5th-degree fitting
        z5 = np.polyfit(ar_norm, y_t, 5)
        p5 = np.poly1d(z5)
        # Variance
        y_fit = p5(ar_norm)
        var = np.std(y_t - y_fit)
        # Feature 8 Overall data 5th-degree fitting variance
        result_np[index, 7] = var

    cut = int(normalized_np.shape[1]*data_cut)
    if(cut):
        trimmed_np = normalized_np[:, cut:-cut]
    else: trimmed_np = normalized_np
    half_n = trimmed_np.shape[1]//2
    # Generate an arithmetic sequence from 0 to 1 (loading segment)
    x_up = np.linspace(0, 1, half_n + 1)  # Including the starting point and the ending point.
    # Generate an arithmetic sequence from 1 to 0 (unloading segment)
    x_down = np.linspace(1, 0, half_n + 1)
    # Remove the first element of arr_down to avoid duplicate intermediate points.
    x_down = x_down[1:]
    # Merge the loading segment and the unloading segment.
    x = np.concatenate((x_up, x_down))
    for index in range(trimmed_np.shape[0]):
        # removing loads below 20%
        y = trimmed_np[index]
        # 5th-order fitting
        z5 = np.polyfit(x, y, 5)
        p5 = np.poly1d(z5)
        # Variance
        y_fit = p5(x)
        var = np.std(y - y_fit)
        # Feature 9 The 5th-order fitting variance of all data after removing loads below 20%
        result_np[index, 8] = var
        # 2th-order fitting
        z2 = np.polyfit(x, y, 2)
        p2 = np.poly1d(z2)
        # Feature 11 The coefficient of the quadratic term in 2th-order polynomials after removing loads below 20%
        result_np[index, 9] = z2[0]
        # Variance
        y_fit = p2(x)
        var = np.std(y - y_fit)
        # Feature 10 The 2th-order fitting variance of all data after removing loads below 20%
        result_np[index, 10] = var
        # 3th-order fitting
        z3 = np.polyfit(x, y, 3)
        if z3[0]!=0:
            # Feature 12 The coefficient based on quadratic and cubic term in 3th-order polynomials after removing loads below 20%
            result_np[index, 11] = -z3[1] / (3*z3[0]) - z3[1] * z3[1] / (3 * z3[0] * z3[0])
    return result_np

if __name__ == "__main__":

    array = np.random.normal(loc=1, scale=2, size=(300, 101))
    result_np = get12global_features(array)
    print(result_np)