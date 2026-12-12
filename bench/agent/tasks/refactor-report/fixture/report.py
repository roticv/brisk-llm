"""Plain-text reports of sales records: (region, product, units, price) tuples."""


def by_region(records):
    totals = {}
    for region, _product, units, price in records:
        totals[region] = totals.get(region, 0) + units * price
    lines = []
    for name in sorted(totals):
        value = totals[name]
        label = name if len(name) <= 12 else name[:11] + "~"
        lines.append(f"{label:<12} {value:>10.2f}")
    lines.append(f"{'TOTAL':<12} {sum(totals.values()):>10.2f}")
    return "\n".join(lines)


def by_product(records):
    totals = {}
    for _region, product, units, price in records:
        totals[product] = totals.get(product, 0) + units * price
    lines = []
    for name in sorted(totals):
        value = totals[name]
        label = name if len(name) <= 12 else name[:11] + "~"
        lines.append(f"{label:<12} {value:>10.2f}")
    lines.append(f"{'TOTAL':<12} {sum(totals.values()):>10.2f}")
    return "\n".join(lines)


def units_by_product(records):
    totals = {}
    for _region, product, units, _price in records:
        totals[product] = totals.get(product, 0) + units
    lines = []
    for name in sorted(totals):
        value = totals[name]
        label = name if len(name) <= 12 else name[:11] + "~"
        lines.append(f"{label:<12} {value:>10.2f}")
    lines.append(f"{'TOTAL':<12} {sum(totals.values()):>10.2f}")
    return "\n".join(lines)
