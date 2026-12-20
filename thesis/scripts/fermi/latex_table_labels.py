import re


TABLE_ACRONYMS = re.compile(r"\b(?:3FHL|4FGL|4FHL|4LAC|LSTs?|MSTs?)\b")


def glossary_table_label(label, *, link=False):
    """Use glossary short forms in display labels for catalogs and arrays."""
    command = "acrshort" if link else "glsentryshort"

    def replace_acronym(match):
        acronym = match[0]
        key = acronym.removesuffix("s").lower()
        if acronym.endswith("s"):
            return rf"\{command}pl{{{key}}}"
        return rf"\{command}{{{key}}}"

    return TABLE_ACRONYMS.sub(replace_acronym, label)
