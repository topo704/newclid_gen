#ifndef TANGENT_HPP
#define TANGENT_HPP

#include "predicate/statement.hpp"
#include "predicate/perp.hpp"
#include "type/point.hpp"
#include "typedef.hpp"

class Tangent : public Statement
{
private:
    Point _o;
    Point _t;
    Point _p;

public:
    Tangent(const Point &o, const Point &t, const Point &p);

    Tangent(const std::vector<statement_arg> &args);

    std::string name() const override;

    std::vector<Point> points() const override;

    std::unique_ptr<Statement> clone() const override;

    std::unique_ptr<Statement> replace(Point p, Point q) const override;

    std::unique_ptr<Statement> normalize() const override;

    bool check_nondegen() const override;

    bool check_equations() const override;

    std::vector<statement_arg> args() const override;

    std::ostream &print(std::ostream &os) const override;

    Point o() const { return _o; }

    Point t() const { return _t; }

    Point p() const { return _p; }

    Perp perp_otp() const;

    std::vector<std::unique_ptr<Equation>> as_equation_dist(bool exp) const override;

    bool numerical_only() const override { return false; }

    bool trivial() const override { return false; }
};

#endif // TANGENT_HPP
