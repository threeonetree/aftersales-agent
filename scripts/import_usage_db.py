"""Import configured demo data. Run python -m scripts.import_usage_db."""
import argparse
import json

from services.usage_database import import_usage_database
from utils.path_tool import get_abs_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profiles", default=get_abs_path("data/external/users.json"))
    parser.add_argument("--records", default=get_abs_path("data/external/records.csv"))
    parser.add_argument("--database", default=get_abs_path("data/runtime/usage.sqlite3"))
    args = parser.parse_args()
    print(json.dumps(import_usage_database(args.profiles, args.records, args.database), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
